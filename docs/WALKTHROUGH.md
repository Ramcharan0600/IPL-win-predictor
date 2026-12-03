# IPL Live Win Predictor: Complete Walkthrough

This document explains the whole project from raw data to the number you see on screen: how the data was prepared, what the models are, how each algorithm makes a prediction, and how the web app gets its answers. Every figure quoted here comes from the executed notebook (`notebooks/final_ml_project.ipynb`, results in `reports/results.json`).

---

## 1. What the project does

A T20 cricket match is decided ball by ball. This project turns that into two supervised machine-learning problems:

| | Task 1: Win probability | Task 2: Score projection |
|---|---|---|
| Type | **Classification** | **Regression** |
| Question | Will the team that is chasing win? | What will the first innings total? |
| Target | `chase_win` (1 = chasing team wins, 0 = loses) | `final_score` (runs) |
| Output | A probability between 0 and 1 | A number of runs, plus an 80 % range |
| Metrics | Accuracy, Precision, Recall, F1, ROC-AUC (also PR-AUC, Brier, log-loss) | MSE, MAE, RMSE, R² |
| Final model | Gradient Boosting (tuned) | Voting ensemble |

Both models read only the **situation of the match** (score, wickets, balls bowled, target and a little recent history). They do not know the players, the pitch or the weather.

## 2. The big picture

```
Cricsheet ball-by-ball CSV
        |
        v
  Jupyter notebook (training layer)
   clean -> build match states -> features -> split by match
   -> baselines -> 21 models -> cross-validation -> tuning -> ensembles
   -> explainability -> error analysis -> pick the final models
        |
        v
  Saved pipelines  (models/*.joblib)      <- feature builder + encoder/scaler + model, together
        |
        v
  FastAPI backend  (/health, /predict, /predict-score, ...)   loads them once, never retrains
        |
        v
  React web app    (sliders, live match, replay, charts)      calls the API for every prediction
```

The notebook is where learning happens. The API and the web app only *use* what was learned.

---

## 3. The data

**Source:** Cricsheet open data, men's IPL (`ipl_male_csv2`, v2.4.0), 2007/08 to 2026.

| | |
|---|---|
| Matches | 1,243 |
| Deliveries (rows) | 295,732 |
| Columns per delivery | 27 (match id, innings, batting/bowling team, venue, runs off the bat, extras, wides, no-balls, wicket type, player dismissed, and so on) |

One row of the raw data is one **delivery** (one ball bowled). From these rows the notebook reconstructs the state of the match after every ball.

### Why this dataset fits

- It is real, complete and public, and it covers many seasons, so there are plenty of examples of every kind of situation.
- The label ("who won") is known for every finished match, so the problem is properly supervised.

### Limitations of the data

- It records **what happened**, not who was batting or bowling in any quality sense; there is no information about pitch, dew, weather or toss in the features.
- About 120 rows come from each match, and they are strongly related to each other. The real amount of independent information is closer to the number of matches (about 1,200) than to the number of rows.

---

## 4. Data understanding and quality checks

Before any modelling the notebook checked types, missing values, duplicates, impossible values and the target balance.

| Check | Result |
|---|---|
| Missing batting team / missing runs | 0 / 0 |
| Fully duplicated delivery rows | 3 |
| Matches with no winner | 25 (16 ties, 9 no result) |
| Rain-affected (Duckworth-Lewis) matches | 23 |
| Matches with a shortened chase (not 20 overs) | 40 |
| Spelling variants of the same ground | 23 merged |
| Renamed teams | 4 merged |

**What this means.** The ball-level data is clean. The real problems are at the **match** level: some matches have no clean "did the chasing team win a normal 20-over chase" answer, and names changed over time (Delhi Daredevils became Delhi Capitals, Kings XI Punjab became Punjab Kings, Royal Challengers Bangalore became Bengaluru, and grounds are spelled in several ways). Left alone, one team would be split into several categories.

**Target balance.** The chasing team won 54.5 % of matches (52.5 % of rows), so the classes are nearly balanced and plain accuracy is a fair metric. First-innings totals average 169.7 runs with a standard deviation of 33.3.

**Outliers.** 25 first-innings totals are statistically extreme (range 67 to 287). They are real cricket, not errors, so they were kept. The average total also rose over time: about 163 in 2008, 183 in 2023, 190 in 2024, 192 in 2025 and 196 in 2026. This **drift** matters later.

## 5. Data cleaning

The notebook removed matches where the question has no clean answer:

| Step | Matches removed |
|---|---|
| No winner or no result | 25 |
| Tied (decided by a super over) | 0 more (already counted above) |
| Rain-affected (Duckworth-Lewis) | 23 |
| Shortened chase (target overs not 20) | 10 more |

| | Before | After |
|---|---|---|
| Matches | 1,243 | **1,185** |
| Deliveries | 295,732 | **285,001** (innings 1 and 2 of clean matches; super-over innings dropped) |

Team and ground names were also standardised (`canon_team`, `canon_venue` in `backend/cricket_features.py`).

---

## 6. From deliveries to "match states"

A model needs one row to describe one situation. The notebook builds a **match state** after every legal delivery:

- `score`: runs so far (runs off the bat plus extras).
- `wickets_down`: dismissals so far (retirements are not counted).
- `balls_bowled`: **legal** deliveries so far. Wides and no-balls add runs but are not counted as balls.
- `runs_last_5`: runs in the last 30 balls (the last five overs).
- `target` (second innings only): first-innings total + 1.

**Labels**

- Chase (second innings): `chase_win = 1` if the batting team won the match. Only states where the result is still open are kept (score below target, wickets below 10, balls below 120). This gives **132,771 states from 1,185 matches**.
- First innings: `final_score` is the total the innings eventually reached. This gives **140,381 states from 1,185 matches**.

---

## 7. Train, validation and test split (and why it is done by match)

The split is **by match and in time**, never by row:

| Part | Matches | Rows | Purpose |
|---|---|---|---|
| Train | 806 | 90,541 | Learn from these |
| Validation | 142 | 16,085 | Compare models, tune, choose |
| Test | 237 | 26,145 | Final check, used once (2023-05-02 to 2026-05-31) |

(About 68 % / 12 % / 20 %; `random_state = 42` everywhere.)

**Why not shuffle rows?** The 120 rows of one match are almost copies of each other. A random row split puts some of a match in training and the rest in testing, so the model is "tested" on matches it has partly seen. The notebook measured this with the same model:

| Split | ROC-AUC |
|---|---|
| Random rows (leaky) | 0.931 |
| By match (honest) | 0.829 |

The leaky split looks about 0.10 better and is simply wrong. All evaluation here uses the by-match split, and cross-validation uses **GroupKFold** with the match as the group.

---

## 8. The preprocessing pipeline

Preprocessing is not a separate step you run by hand. It lives **inside** the saved model as a scikit-learn `Pipeline`:

```
raw match state  ->  [1] feature builder  ->  [2] ColumnTransformer  ->  [3] model  ->  prediction
```

**[1] Feature builder** (`ChaseFeatureBuilder` for the chase, `InningsFeatureBuilder` for the first innings)

1. Standardises team and ground names.
2. Converts numbers safely and clips impossible values (balls to 0-120, wickets to 0-10, score at least 0).
3. **Fills a missing `runs_last_5`:** if the user does not supply it, the model assumes the innings run rate continued (`score` in the first 30 balls, otherwise `score * 30 / balls_bowled`). The API reports this in `imputed_fields`.
4. Groups grounds: only grounds with at least 1,500 training rows keep their own category; the rest become `other ground`.
5. Computes all the engineered features (next section).

**[2] ColumnTransformer**

- Numeric columns are passed through unchanged for tree models, or **standardised** (`StandardScaler`: subtract the mean, divide by the standard deviation) for Logistic Regression, Naive Bayes and the linear regressors, where scale matters.
- The categorical column `phase` is **one-hot encoded** (`OneHotEncoder`): one 0/1 column per category. `handle_unknown="ignore"` means a name never seen in training causes no error.

**[3] The model**, described in section 11.

**Why this design?**

- **No leakage:** the scaler and encoder are fitted on training data only. Validation and test data are only transformed.
- **No train/serve mismatch:** the saved file contains the builder, so the API cannot preprocess differently from training. The API sends raw match-state columns and the pipeline does the rest.

---

## 9. Feature engineering

Raw inputs describe the score. Cricket is about the **gap between what is needed and what is possible**. These features express that.

**Chase features** (`ChaseFeatureBuilder`)

| Feature | Formula | Meaning |
|---|---|---|
| `balls_left` | 120 - balls_bowled | Time remaining |
| `wickets_left` | 10 - wickets_down | Batting resources remaining |
| `runs_left` | target - score | Runs still needed |
| `crr` | score x 6 / balls_bowled | Current run rate (per over) |
| `rrr` | runs_left x 6 / balls_left (capped at 36) | **Required run rate**: pace needed to win |
| `rrr_minus_crr` | rrr - crr | How much faster than now they must score |
| `runs_per_wicket_left` | runs_left / wickets_left | Runs each remaining wicket must contribute |
| `par_ratio` | score / (target x balls_bowled/120) | Above 1 means ahead of an even chase |
| `resources_left` | (balls_left/120) x (wickets_left/10) | Simple Duckworth-Lewis-style share of the innings left |
| `runs_last5`, `last5_rate` | runs and rate in the last 30 balls | Momentum |
| `form_vs_crr` | last5_rate - crr | Is the team speeding up or slowing down? |
| `phase` | powerplay (overs 1-6), middle (7-15), death (16-20) | Stage of the innings |

**First-innings features** (`InningsFeatureBuilder`) use the same building blocks, plus two simple projections: `projected_crr` (current score plus the current run rate carried forward) and `projected_last5` (the same using the last five overs' rate).

The required rate is capped at 36 (six runs off every ball) so that last-ball situations do not produce extreme values; this affects about 1.7 % of rows.

---

## 10. Feature selection

Two kinds of evidence were used, both fitted on training data and scored on validation data.

**Mutual information** (how much each feature tells you about the label), top four: `rrr` 0.221, `rrr_minus_crr` 0.192, `target` 0.188, `runs_per_wicket_left` 0.172.

**Ablation** (add feature blocks and watch validation ROC-AUC with a LightGBM):

| Feature set | Columns | ROC-AUC | Log-loss |
|---|---|---|---|
| A: runs, balls, wickets left | 3 | 0.8768 | 0.4433 |
| B: A + chase ratios | 9 | 0.8705 | 0.4581 |
| C: B + momentum | 12 | 0.8708 | 0.4574 |
| **D: C + stage of innings (selected)** | **15** | 0.8704 | 0.4579 |
| E: D + teams | 41 | 0.8565 | 0.4772 |
| F: E + ground | 57 | 0.8445 | 0.5097 |
| G: D + absolute target and score | 17 | 0.8401 | 0.5356 |

**Reading this honestly**

- The three core numbers already capture almost everything. Ratios, momentum and phase do not change accuracy measurably; they make the signal easier for simple models (like Logistic Regression) to use and easier to explain.
- Adding **teams** or **ground** makes things **worse**. Team strength changes between seasons, so what is learned from old seasons does not carry over, and these columns add many sparse inputs.
- Adding the absolute **target and score** also hurts: together with `balls_bowled` they almost identify a single match, so a flexible model memorises matches instead of learning cricket.

**Decision.** Keep the situation features and `phase`. Drop absolute `target` and `score`, and drop team and ground from the models. The app still asks for teams and ground (they label the result and are validated), but the predictions rest on the match situation. A useful finding in itself: *the state of the match tells the model more than a team's name does.*

---

## 11. The models and how each one predicts

Eleven classifiers and ten regressors were trained. Below is the idea behind each, how it turns inputs into a prediction, and how it did.

### 11.1 Baselines (the bar to beat)

| Baseline | Classification (validation) | 
|---|---|
| Always predict the majority class | Accuracy 0.497, ROC-AUC 0.50 |
| Rule: chasing team wins if current rate beats required rate | Accuracy **0.729**, ROC-AUC 0.812 |

For regression, predicting the **average total** (169.7) gives validation MAE 25.67 runs. Carrying the current run rate forward is *worse* (MAE 27.26), because early in an innings the run rate is a noisy guide. Any real model must beat these.

### 11.2 Individual classifiers

**Logistic Regression** (a linear model)
- *Idea:* a weighted sum of the features, squashed into a probability.
- *How it predicts:* `logit = intercept + w1*x1 + w2*x2 + ...` on standardised features, then `P(win) = 1 / (1 + e^-logit)`. Each feature pushes the odds up or down by a fixed weight.
- *Strengths:* fast, easy to explain, well calibrated. *Weakness:* can only draw straight-line boundaries.
- *Tuning:* best `C = 0.1` (stronger regularisation). *Test:* accuracy 0.802, ROC-AUC 0.906.

**Gaussian Naive Bayes**
- *Idea:* assumes features are independent and bell-shaped within each class, then applies Bayes' rule.
- *How it predicts:* multiplies the likelihood of each feature value under "win" and under "lose", compares the two.
- *Weakness:* our features are strongly related (runs left, required rate...), which breaks the independence assumption, so its probabilities are overconfident (calibration error 0.154 against about 0.026 for the best models).

**Decision Tree**
- *Idea:* a flowchart of yes/no questions on features ("is the required rate above 9.1?").
- *How it predicts:* the state follows the questions down to a leaf; the answer is the share of training examples at that leaf that won.
- *Weakness:* left unrestricted it memorises the training data (training AUC 0.98, validation 0.76). Tuning (`max_depth = 6`, `min_samples_leaf = 100`) lifted validation AUC from 0.757 to 0.867.

**Random Forest** (bagging)
- *Idea:* many different trees averaged.
- *How it predicts:* each of the 150-250 trees is trained on a random sample of rows and sees a random subset of features at each split; the forest's probability is the average of the trees' probabilities.
- *Why it works:* individual trees overfit in different ways; averaging cancels the noise. *Tuning:* `n_estimators 250`, `min_samples_leaf 40`, `max_features 0.3`.

**Extra Trees** is a Random Forest that also picks the split thresholds at random. It is faster and often smoother.

**AdaBoost** (boosting)
- *Idea:* train small trees one after another; each new tree concentrates on the examples the previous ones got wrong.
- *How it predicts:* a weighted vote of 100 shallow trees (depth 3), where better trees get more weight.

**Gradient Boosting** (boosting, **the final classifier**)
- *Idea:* also builds trees one after another, but each new tree is fitted to the **remaining error** of the model so far.
- *How it predicts:* start from the base rate, then add a small contribution from each tree: `score = base + 0.05 x tree1 + 0.05 x tree2 + ...` (100 trees of depth 3, learning rate 0.05, each trained on a 60 % sample). The sum is turned into a probability with the same sigmoid as logistic regression.
- *Why it wins:* it captures curved, interacting effects (for example that the same required rate is far harder with few wickets in hand).

**XGBoost** and **LightGBM** are fast, regularised implementations of gradient boosting. Both were tuned with randomised search.

### 11.3 Ensembles that combine models

- **Voting (soft):** averages the probabilities of Logistic Regression, Random Forest, XGBoost and LightGBM.
- **Stacking:** the same four models make predictions; a final Logistic Regression learns how to weigh them (trained on out-of-fold predictions so it does not learn from answers it has seen).

### 11.4 Regression models (first-innings total)

Linear Regression, Ridge (linear with a penalty on large weights), Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, plus **Voting** (Ridge + Random Forest + XGBoost + LightGBM averaged) and **Stacking**. The prediction is a number of runs (never below the current score). The tree models and boosters work as above, but each leaf holds an **average of runs** and not a win share.

---

## 12. Evaluation: what the metrics mean

For classification, the confusion matrix on the validation set (16,085 states, final model) is:

| | Predicted lose | Predicted win |
|---|---|---|
| **Actually lost** | 6,537 (true negative) | 1,560 (false positive) |
| **Actually won** | 1,855 (false negative) | 6,133 (true positive) |

| Metric | Plain meaning |
|---|---|
| **Accuracy** | Share of states called correctly |
| **Precision** | When the model says "chasing team wins", how often that is right |
| **Recall** | Of the states that were wins, how many the model found |
| **F1** | Balance of precision and recall |
| **ROC-AUC** | Chance that a randomly chosen winning state is ranked above a randomly chosen losing one (0.5 = coin toss, 1.0 = perfect) |
| **Brier score / log-loss** | How good the **probabilities** are (lower is better); they punish confident wrong answers |

For regression: **MAE** (average miss, in runs), **MSE** (average squared miss, punishes big misses), **RMSE** (square root of MSE, back in runs) and **R²** (share of the variation in totals explained; 0 = no better than the average, 1 = perfect).

No single metric is trusted alone; the app and the report show them all.

## 13. Cross-validation

Five-fold **GroupKFold** by match on the training matches. Results (ROC-AUC mean ± standard deviation):

| Model | CV ROC-AUC | CV accuracy |
|---|---|---|
| Logistic Regression | 0.871 ± 0.015 | 0.777 |
| Extra Trees | 0.868 ± 0.017 | 0.775 |
| Gradient Boosting | 0.865 ± 0.016 | 0.771 |
| XGBoost | 0.864 ± 0.016 | 0.769 |
| AdaBoost | 0.863 ± 0.017 | 0.767 |
| Random Forest | 0.860 ± 0.015 | 0.764 |
| LightGBM | 0.858 ± 0.015 | 0.763 |
| Gaussian Naive Bayes | 0.833 ± 0.024 | 0.753 |
| Decision Tree | 0.774 ± 0.018 | 0.714 |

The spread between folds is small (about 0.015), so the models are stable. The ranking matches validation, which gives confidence that the choice is not luck.

**Learning curve.** As training data grows, training AUC falls (0.9998 to 0.935) while cross-validated AUC rises (0.824 to 0.856). The gap is closing and the CV curve is flattening: more data helps a little, but the limit is the information in the features, not the amount of data.

## 14. Hyperparameter tuning

`GridSearchCV` (small spaces) and `RandomizedSearchCV` (large spaces), both with match-grouped 3-fold CV on **training matches only**, scored by **log-loss** because the product is a probability. The test set was never used.

| Model | Best settings found | Validation AUC: default to tuned |
|---|---|---|
| Logistic Regression | C = 0.1 | 0.878 to 0.878 |
| Decision Tree | max_depth 6, min_samples_leaf 100 | 0.757 to **0.867** |
| Random Forest | 250 trees, leaf 40, max_features 0.3 | 0.855 to 0.866 |
| **Gradient Boosting** | 100 trees, depth 3, lr 0.05, subsample 0.6, leaf 20 | 0.875 to **0.879** |
| XGBoost | 200 trees, depth 3, lr 0.05, subsample 0.6, colsample 0.5 | 0.876 to 0.877 |
| LightGBM | 200 trees, 15 leaves, lr 0.05 | 0.869 to 0.876 |

For regression, tuning XGBoost and LightGBM moved validation MAE by less than 0.01 run. **Tuning helps most where a model overfits badly (the decision tree) and barely at all where the defaults were already sensible.**

## 15. Ensembles and model diversity

An ensemble only helps if its members make **different mistakes**. The notebook measured this on validation data:

- Average correlation between the members' errors: **0.75** (range 0.45 to 0.94). Linear and tree models disagree most (0.83 between Logistic Regression and the tree family).
- Average member accuracy 0.787; the ensembles reach 0.788 (voting) and 0.791 (stacking).
- An "oracle" that picked the right member for every row would reach 0.830, so there is some room, but the members share most of their errors.

**Takeaway.** The models are all reading the same few numbers, so they err on the same states and ensembling adds only a tiny gain. This matches the findings on features: the information, not the algorithm, is the limit.

---

## 16. Explainability: why the model says what it says

**Permutation importance** (shuffle one feature and see how much validation performance drops):

| Feature | Importance |
|---|---|
| `rrr` (required run rate) | 0.135 |
| `runs_per_wicket_left` | 0.091 |
| `rrr_minus_crr` | 0.022 |
| `wickets_left` | 0.020 |
| `runs_left` | 0.006 |
| `par_ratio` | 0.004 |
| everything else, including `phase` | below 0.003 |

**SHAP** (how much each feature pushed individual predictions up or down) gives the same order: `rrr`, `runs_per_wicket_left`, `rrr_minus_crr`, `wickets_left`.

**In plain words:** the model mostly asks *how fast must they score* and *how many wickets are left to do it*. Higher required rate lowers the win chance; more wickets in hand raises it. Direction and size match cricket sense.

**Important:** importance describes what the model uses, **not what causes a win**. A high required rate does not cause a loss; it signals a hard position.

---

## 17. Error analysis and calibration

- **Early overs are hard.** Error by over (validation): 30 % in over 1, about 25 % over overs 2 to 5, 18 % by over 16, and 10 % in over 20. Test accuracy follows: 68 % in the first over of the chase, 77 % around over 7, 86 % around over 13 and 92 % in the last overs. The match genuinely is open early; this is expected, not a flaw.
- **Confidence tracks reliability.** In the lowest confidence band the error rate is 47 %; in the highest it is 4 %.
- **High-confidence errors exist:** 205 of 4,834 high-confidence states were wrong. These are typically late collapses or a rapid finish: swings a state-only model cannot foresee.
- **Calibration.** When the best models say 70 %, the chasing team really wins close to 70 % of the time (expected calibration error about 0.026 for Gradient Boosting and Logistic Regression; Naive Bayes is badly overconfident at 0.154).

## 18. Final model selection and results

**Selection rule (validation data only):** lowest log-loss; if models are within 0.002, take the simpler / faster. Gradient Boosting (tuned) won for classification. For regression the rule is lowest MAE, with ties within 0.15 runs going to the faster model; the Voting ensemble won.

**Test set (237 unseen matches, used once)**

| Classification | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Gradient Boosting (tuned)** | **0.799** | 0.886 | 0.709 | 0.788 | **0.903** |
| Logistic Regression | 0.802 | 0.884 | 0.718 | 0.792 | 0.906 |
| XGBoost | 0.802 | 0.886 | 0.718 | 0.793 | 0.904 |
| Stacking | 0.802 | 0.890 | 0.712 | 0.791 | 0.906 |
| Baseline: required-rate rule | 0.755 | 0.772 | 0.760 | 0.766 | 0.838 |

The best models are within 0.003 of each other. Gradient Boosting was chosen on validation evidence, and it beats the rule by about 4.4 accuracy points and 0.065 ROC-AUC.

| Regression | MAE | RMSE | MSE | R² |
|---|---|---|---|---|
| **Voting ensemble** | **19.06** | 26.21 | 687 | 0.461 |
| Gradient Boosting | 19.08 | 26.29 | 691 | 0.46 |
| Linear Regression | 19.47 | 26.42 | 698 | 0.45 |
| Baseline: run-rate projection | 28.11 | 44.88 | 2014 | -0.58 |

**Why test MAE (19.1) is higher than validation MAE (16.3).** The test period (2023 to 2026) has much higher scoring than earlier seasons (average first-innings total about 190 against about 165), so a model trained on older data under-predicts. This is the **drift** noted earlier and is the main reason to retrain every season.

**Why R² is only 0.46.** Early in an innings the final total is genuinely uncertain, whatever the model. MAE falls from 25 runs after over 1 to 3.8 runs after over 20.

**Prediction range.** The 80 % range is built from validation errors, separately for powerplay, middle and death overs (10th and 90th percentile of error): powerplay -31.7 to +42.6 runs, middle -24.2 to +29.2, death -10.0 to +14.0. On the test matches it covered **76.9 %** of totals (target 80 %), slightly narrow because of the drift above.

---

## 19. Worked example: one prediction, step by step

**Situation (Win predictor defaults):** Chennai Super Kings are chasing **178** against Delhi Capitals. After **16 overs (96 balls)** they are **120 for 4**.

**Step 1: the API receives the raw state**

```json
{ "batting_team": "Chennai Super Kings", "bowling_team": "Delhi Capitals",
  "venue": "Feroz Shah Kotla", "score": 120, "wickets_down": 4, "overs": 16.0, "target": 178 }
```

The API checks it (the teams must differ, score below target, overs in cricket notation, and so on) and converts overs to balls: 16.0 overs = 96 balls.

**Step 2: the feature builder computes the features**

| Feature | Value | How |
|---|---|---|
| balls_left | 24 | 120 - 96 |
| wickets_left | 6 | 10 - 4 |
| runs_left | 58 | 178 - 120 |
| crr | 7.50 | 120 x 6 / 96 |
| rrr | **14.50** | 58 x 6 / 24 |
| rrr_minus_crr | 7.00 | 14.5 - 7.5 |
| runs_per_wicket_left | 9.67 | 58 / 6 |
| par_ratio | 0.84 | 120 / (178 x 96/120): behind an even chase |
| resources_left | 0.12 | (24/120) x (6/10) |
| runs_last5 | 37.5 | not supplied, so estimated as 120 x 30/96 |
| phase | death | over 17 onward |

**Step 3: the model turns these into a probability.** Each model, given the same features, produces:

| Model | P(Chennai win) |
|---|---|
| Gradient Boosting (the default) | **0.20** |
| XGBoost | 0.19 |
| Logistic Regression | 0.18 |
| LightGBM | 0.22 |
| Voting | 0.25 |
| Stacking | 0.14 |
| AdaBoost / Extra Trees / Random Forest | 0.36 / 0.35 / 0.40 |
| Decision Tree (untuned, deep) | 0.40 |
| Naive Bayes (overconfident) | 0.01 |

The strong models agree on roughly 15 to 25 %. The simple untuned ones sit higher or lower, which is why the app lets you compare them.

**How two of them got there**

- *Logistic Regression:* it adds up weighted features. The biggest pushes toward "lose" are the required rate (-0.77), the gap between required and current rate (-0.61) and few balls left (-0.51); the biggest push toward "win" is runs per wicket left (+0.68, since 9.7 runs per wicket is a lot to ask) and runs left (+0.32). With the intercept (-0.19) the total is **-1.50**, and `1 / (1 + e^1.50)` = **0.18**.
- *Decision Tree:* the state is routed by questions. "Is the required rate above 9.13?" yes. "Is rrr minus crr above 3.81?" yes. "...above 6.42?" yes. "Is rrr above 10.65?" yes. After a few more splits it lands in a leaf holding past states like this one, where 40 % were won.
- *Gradient Boosting:* starts from the base rate and adds the corrections from 100 small trees; with a required rate of 14.5 almost every tree pushes toward "lose", and the sum becomes a 20 % win chance.

**Step 4: the API answers**

```json
{ "win_probability": 0.2023, "lose_probability": 0.7977, "predicted_class": "chasing team loses",
  "favourite": "Delhi Capitals", "confidence": "strong favourite",
  "situation": { "runs_left": 58, "balls_left": 24, "wickets_left": 6,
                 "current_run_rate": 7.5, "required_run_rate": 14.5 },
  "imputed_fields": ["runs_last_5"], "warnings": [], "model": { "id": "gradient_boosting", ... } }
```

**Step 5: the web app** turns that into the number, the bar and the sentence ("Delhi Capitals are comfortably ahead...") you see on screen.

### Regression example

**Situation:** Mumbai Indians batting first, **88 for 2 after 10 overs**. The builder computes `crr = 8.8`, `balls_left = 60`, `wickets_left = 8`, `resources_left = 0.40`, `projected_crr = 176` (88 + 8.8 x 60/6). Each Voting member predicts: Ridge **179.2**, Random Forest **186.8**, XGBoost **182.3**, LightGBM **183.7**; the Voting ensemble averages them to **183**. The 80 % range for the middle overs adds the validation error quantiles (-24 and +29): about **159 to 212**. The simple run-rate projection would have said 176, so the model expects the team to accelerate in the final overs. (Wickets matter: with 6 wickets lost instead of 2, the same score projects to about 166.)

---

## 20. Saving the models and serving them

**Persistence.** Each trained pipeline is saved whole with `joblib.dump(pipeline, ...)`:

- `models/model_pipeline.joblib`: the default classifier (the file named in the assignment).
- `models/classification/*.joblib` (11) and `models/regression/*.joblib` (10).
- `models/registry.json`: lists every model (id, name, family, test metrics) and which is the default; `models/model_metadata.json`: teams, grounds, feature lists and the data/split facts shown in the app.

The notebook reloads every file and checks that it reproduces the same predictions (all 21 passed).

**Backend (FastAPI, `backend/`).** At start-up it loads the registry and the default pipelines **once**; requests only call `predict` and never train.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Is the service up and the model loaded? |
| `GET /models` | Every model and its metrics |
| `POST /predict` | Win probability of the chasing team (any classifier via `model_id`) |
| `POST /predict-score` | Projected total with an 80 % range |
| `POST /win-curve` | Probability after every over of a held-out match |
| `GET /project`, `/model-info`, `/options`, `/samples`, `/documentation` | Data for the web app |

Input is validated by Pydantic (cricket rules, value ranges) and errors return structured JSON: HTTP 422 for invalid values and 404 for an unknown model.

**Frontend (React + Vite, `frontend/`).** Every number on the prediction pages is fetched from the API. Moving a slider sends a new request (after a short pause), so the result updates in real time; the live-match page sends one request per ball.

---

## 21. Limitations, fairness and what comes next

- **No players, pitch, weather or toss.** Two chases at the same score look identical to the model.
- **Drift.** Scoring has risen steadily, so the models must be retrained each season; the range for projected scores is slightly too narrow on recent data.
- **State-only memory.** The model does not see the ball-by-ball history beyond the last five overs.
- **Sample size.** About 1,200 matches is the real sample size; rows from one match are not independent.
- **Use.** The output is an estimate for analysis and education. It is not betting advice.
- **Privacy.** The data is public match records; no personal data is collected by the app.

**Realistic next steps:** player-level strength features, pitch and weather data, a live data feed, sequence models over the ball history, per-season retraining with drift monitoring, and logging for production use.

---

## 22. Quick answers (viva cheat sheet)

- **Why classification and regression?** One predicts a category (win/lose, as a probability); the other predicts a number (runs).
- **Why split by match?** Rows of one match are near-copies, so a row split leaks answers (AUC 0.931 versus the honest 0.829).
- **Why is the preprocessing inside the pipeline?** So training and serving use identical steps and nothing is fitted on test data.
- **Why was the test set used only once?** Using it to choose models would make the final score optimistic.
- **Why did tuning help little?** Defaults were already near the limit set by the information in the features.
- **Why did ensembles help little?** Members err on the same states (error correlation 0.75).
- **Why is accuracy low early in the chase?** The match is genuinely open; the model correctly stays near 50 %.
- **Which features matter most?** The required run rate, runs needed per remaining wicket, and wickets in hand.
- **Why did Gradient Boosting beat a simpler model?** It matched Logistic Regression's accuracy on the test set (within 0.003); it was chosen on validation log-loss. The simple model is a strong alternative, which is itself a finding.
- **What would improve it most?** Better information (players, pitch, weather), not a fancier algorithm.
