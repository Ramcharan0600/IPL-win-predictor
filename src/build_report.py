"""Builds reports/project_report.docx from reports/results.json, models/*.json and reports/figures (all numbers come from the notebook run)."""
import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "reports/results.json").read_text(encoding="utf-8"))
M = json.loads((ROOT / "models/model_metadata.json").read_text(encoding="utf-8"))
REG = json.loads((ROOT / "models/registry.json").read_text(encoding="utf-8"))
F = ROOT / "reports/figures"
d = Document(); d.styles["Normal"].font.name = "Calibri"; d.styles["Normal"].font.size = Pt(11)

def f(v):
    if isinstance(v, float): return f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"
    if isinstance(v, (list, tuple)): return ", ".join(map(f, v[:8]))
    if isinstance(v, dict): return "; ".join(f"{k}: {f(x)}" for k, x in v.items())
    return str(v)
def h(t, l=1): d.add_heading(t, l)
def p(t): d.add_paragraph(t)
def table(data, first=""):
    if data is None: return
    if isinstance(data, list) and data and isinstance(data[0], dict): rows = [("", r) for r in data]; named = False
    elif isinstance(data, dict) and data and all(isinstance(v, dict) and all(not isinstance(x, (dict, list)) for x in v.values()) for v in data.values()): rows = list(data.items()); named = True
    else:
        items = data.items() if isinstance(data, dict) else [("value", data)]
        t = d.add_table(rows=0, cols=2); t.style = "Light Grid Accent 1"
        for k, v in items:
            c = t.add_row().cells; c[0].text = str(k).replace("_", " "); c[1].text = f(v)
        return
    cols = list(dict.fromkeys(c for _, r in rows for c in r))[:9]
    t = d.add_table(rows=1, cols=len(cols) + named); t.style = "Light Grid Accent 1"
    hd = t.rows[0].cells
    if named: hd[0].text = first
    for i, c in enumerate(cols): hd[i + named].text = c.replace("_", " ")
    for k, r in rows:
        c = t.add_row().cells
        if named: c[0].text = str(k)
        for i, col in enumerate(cols): c[i + named].text = f(r.get(col, ""))
    for row in t.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                for run in para.runs: run.font.size = Pt(8.5)
def fig(name, cap):
    if (F / name).exists(): d.add_picture(str(F / name), width=Inches(6.3)); c = d.add_paragraph(cap); c.runs[0].italic = True

fc, fr = M["final"]["classification"], M["final"]["regression"]
tc, tr = fc["test"], fr["test"]
cls = [m for m in REG["models"] if m["task"] == "classification"]; reg = [m for m in REG["models"] if m["task"] == "regression"]
d.add_heading("IPL Live Win Predictor: Win Probability and Score Projection from Ball-by-Ball Data", 0)
p("Final Machine Learning Project: technical report. Notebook: notebooks/final_ml_project.ipynb. Model artifact: models/model_pipeline.joblib. Backend: FastAPI. Frontend: React.")

h("1. Abstract")
p(f"This project builds two supervised models on {M['dataset']['deliveries']:,} deliveries from {M['dataset']['matches']:,} IPL matches (Cricsheet): a classifier that estimates the probability that the chasing team wins from the live match state, and a regressor that projects the first-innings total. {len(cls)} classifiers and {len(reg)} regressors (linear, tree, bagging, boosting, voting and stacking ensembles) were compared with match-grouped cross-validation and randomized hyper-parameter search. On the untouched test matches the final classifier ({fc['name']}) reaches accuracy {tc['Accuracy']:.3f}, F1 {tc['F1']:.3f} and ROC-AUC {tc['ROC_AUC']:.3f}; the final regressor ({fr['name']}) reaches MAE {tr['MAE']:.2f} runs, RMSE {tr['RMSE']:.2f}, R2 {tr['R2']:.3f}. Complete pipelines are saved with joblib, served by a FastAPI backend and used by a React web application with a real-time live-match mode.")
h("2. Problem Statement"); p("Who is likely to win a T20 chase, and what will the first innings total be, given only the situation on the field? Existing rules of thumb (required rate versus current rate, run-rate projection) ignore wickets in hand and stage of the innings. A calibrated, data-driven estimate is useful to analysts, broadcasters and strategy teams.")
h("3. Objectives")
for t in ["Classification: predict chase_win (1/0) and report a probability. Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, Brier.", "Regression: predict final_score. Metrics: MSE, MAE, RMSE, R2.", "Compare at least four algorithms, Random Forest, two or more boosting methods and Voting/Stacking.", "Export the full preprocessing + model pipeline and serve it through an API and web UI."]: d.add_paragraph(t, style="List Bullet")
h("4. Domain and Real-World Context"); p("Sports analytics. Live win probability is used in broadcasts and strategy. The system supports users by quantifying how a wicket or boundary changes the chase. It is a decision-support tool, not a betting tool.")
h("5. Dataset Source and Description"); p("Source: Cricsheet ball-by-ball open data (https://cricsheet.org/downloads/), men's IPL, ipl_male_csv2."); table(R["dataset"]); h("Cleaning: rows before and after", 2); table(R["cleaning"]); h("Match states", 2); table(R["states"])
h("6. Feature Description")
p("Raw inputs: batting_team, bowling_team, venue, score, wickets_down, balls_bowled, target (chase only), runs_last_5 (optional). Match id and date are identifiers and are dropped.")
table({"classification numeric": M["features"]["classification"]["numeric"], "classification categorical": M["features"]["classification"]["categorical"], "regression numeric": M["features"]["regression"]["numeric"]})
h("7. Data Quality Analysis"); table(R["quality"]); h("Target distribution", 2); table(R["target"]); h("Outliers", 2); table(R["outliers"])
h("8. Exploratory Data Analysis")
for fn, c in [("01_target_distribution.png", "Target distribution."), ("02_feature_distributions.png", "Important feature distributions."), ("03_feature_target.png", "Feature versus target: win rate rises as the required rate falls and wickets in hand grow."), ("04_correlation.png", "Correlation heat-map."), ("05_outliers.png", "Outlier analysis: extreme totals are genuine cricket, so they were kept."), ("06_domain_chase_heatmap.png", "Domain visualisation: chase win rate by runs needed and balls left.")]: fig(fn, c)
h("9. Preprocessing"); p("Splits are by match and in time (older matches train, next block validates, newest about 20% tests) with random_state=42. Encoders, scalers and the feature builder are fitted on training data only inside a scikit-learn Pipeline, so no information leaks from validation or test data."); table(R["split"]); h("Why splitting by match matters", 2); table(R["leakage_demo"]); fig("08_split.png", "Matches per partition.")
h("10. Feature Engineering"); p("Derived features capture the chase arithmetic: runs left, balls left, wickets left, current and required run rate, their gap, resources left, momentum from the last 30 balls (imputed when missing) and the stage of the innings. Team and ground are encoded as categories.")
h("11. Feature Selection"); table(R["feature_selection"]); fig("07_feature_selection.png", "Feature selection evidence.")
h("12. Machine Learning Models"); p("Classifiers: " + ", ".join(m["name"] for m in cls) + ". Regressors: " + ", ".join(m["name"] for m in reg) + ". Baselines (validation):"); table(R["baseline_val"], "baseline"); table(R["reg_baselines_val"], "baseline")
h("13. Model Comparison (test set)")
table({m["name"]: m["metrics"]["test"] for m in cls}, "classification model"); table({m["name"]: m["metrics"]["test"] for m in reg}, "regression model")
for fn, c in [("09_individual_model_comparison.png", "Individual classifiers (validation)."), ("10_roc_pr_confusion.png", "ROC, precision-recall and confusion matrix."), ("11_accuracy_by_over.png", "Accuracy by stage of the chase."), ("15_all_models_comparison.png", "All classifiers."), ("23_regression_comparison.png", "Regression comparison and residuals.")]: fig(fn, c)
h("14. Cross-Validation"); p("Grouped k-fold (all states of a match in the same fold). Compare with validation and test scores for stability."); table(R["cv"], "model"); fig("12_cross_validation.png", "ROC-AUC across folds."); fig("13_learning_curve.png", "Learning curve.")
h("15. Hyperparameter Tuning"); p("RandomizedSearchCV with match-grouped folds on training matches only; test data never used."); table(R["tuning"], "model"); table(R["reg_tuning"], "model"); fig("14_hyperparameter_tuning.png", "Default versus tuned.")
h("16. Ensemble Learning"); p("Bagging: Random Forest (compulsory), Extra Trees. Boosting: AdaBoost, Gradient Boosting, XGBoost, LightGBM. Combination: Voting and Stacking. Results are in the comparison tables above.")
h("17. Model Diversity"); p("An ensemble helps only if members make different errors; pairwise prediction correlation and disagreement were measured."); table(R["diversity"]); fig("16_model_diversity.png", "Model diversity.")
h("18. Explainability and Feature Importance"); p("Permutation importance, SHAP and partial dependence. Importance shows what the model relies on, not causation."); table(R["permutation"]); fig("17_permutation_importance.png", "Permutation importance."); fig("18_shap_summary.png", "SHAP summary."); fig("19_partial_dependence.png", "Partial dependence.")
h("19. Error Analysis"); table(R["error_analysis"]); fig("20_error_analysis.png", "Error cases."); fig("21_calibration.png", "Calibration."); table(R["calibration"])
h("20. Final Model Selection"); p(f"Selected on validation data only, preferring the simpler model among near-ties. Classification: {fc['name']} (test accuracy {tc['Accuracy']:.3f}, precision {tc['Precision']:.3f}, recall {tc['Recall']:.3f}, F1 {tc['F1']:.3f}, ROC-AUC {tc['ROC_AUC']:.3f}). Regression: {fr['name']} (test MAE {tr['MAE']:.2f}, RMSE {tr['RMSE']:.2f}, R2 {tr['R2']:.3f}, MSE {tr['MSE']:.1f})."); fig("22_final_test_evaluation.png", "Final models on the test matches.")
h("21. ML Pipeline and Model Persistence"); p(f"Each saved file is a complete scikit-learn Pipeline (feature builder, encoder/scaler, model). The default classifier is models/model_pipeline.joblib; all {len(REG['models'])} models are in models/classification and models/regression with registry.json (version {REG['version']}). Reload verification:"); table(R["reload"])
h("22. Backend API Architecture"); p("FastAPI loads the saved pipelines at start-up and never retrains. Endpoints: GET /health, GET /models, POST /predict (probability, class, confidence), POST /predict-score (score and 80% interval), POST /win-curve, GET /project. Inputs are validated (cricket rules); errors return structured JSON (422 invalid input, 404 unknown model).")
fig("25_architecture.png", "System architecture.")
h("23. Frontend UI"); p("React + Vite web app: Live match (ball-by-ball real-time probability), Win predictor, Score predictor, Replay of held-out matches, Models (all metrics), Project (the full notebook story with plots) and About.")
h("24. Frontend-Backend-ML Integration"); p("User input -> React -> HTTP JSON -> FastAPI -> joblib pipeline -> prediction -> JSON -> React result. Verified with the notebook TestClient demo and live requests (health ok, prediction returned, invalid input rejected):"); table(R["api_demo"])
h("25. Deployment"); p("render.yaml (one Render web service serving API and built app, health check /health) and a Dockerfile are provided. Steps: push the repository, create the service from render.yaml, wait for the build, open the URL and run a prediction. Live URL: to be added after deployment.")
h("26. Results and Interpretation"); p(f"The model clearly beats simple rules, is best late in the chase and stays near 50% in the early overs, which is correct behaviour because the match is genuinely open. The first-innings projection has MAE {tr['MAE']:.1f} runs. Gains from tuning and ensembling are small compared with the gains from engineered chase features and match-level splitting.")
h("27. Limitations"); 
for t in ["No player, pitch, weather or toss information.", "Rows from one match are dependent; the effective sample size is the number of matches.", "Scoring rates drift, so models need retraining each season.", "20-over uninterrupted matches only.", "Fairness/privacy: data contains no personal data beyond public match records; probabilities must not be used for betting."]: d.add_paragraph(t, style="List Bullet")
h("28. Future Improvements"); p("Player-level ratings, pitch/weather features, a live data feed, sequence models, scheduled retraining with drift monitoring, authentication and logging for production.")
h("29. Conclusion"); p("The project delivers the full workflow from problem definition to a deployed-ready application: data cleaning, EDA, feature engineering, multiple models, cross-validation, tuning, ensembles, explainability, error analysis, joblib pipeline export, FastAPI backend and React frontend with real-time prediction.")
h("30. References"); 
for t in ["Cricsheet, ball-by-ball data. https://cricsheet.org", "Pedregosa et al., Scikit-learn: Machine Learning in Python, JMLR 2011.", "Chen and Guestrin, XGBoost, KDD 2016.", "Ke et al., LightGBM, NeurIPS 2017.", "Lundberg and Lee, A Unified Approach to Interpreting Model Predictions (SHAP), 2017."]: d.add_paragraph(t, style="List Number")
out = ROOT / "reports/project_report.docx"; d.save(out); print("wrote", out)
