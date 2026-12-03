from nbhelp import md, code

md(r"""
# 15. Multiple Machine Learning Models (classification)
Eleven algorithms from five families are trained on the **training matches** and compared on the **validation matches**. Each one is a complete pipeline (features + encoding + scaling + model).

| Family | Algorithms | Strength | Limitation |
|---|---|---|---|
| Linear / probabilistic | **Logistic Regression**, **Gaussian Naive Bayes** | fast, smooth, calibrated (LR), easy to explain | cannot model interactions such as runs x balls x wickets unless engineered |
| Single tree | **Decision Tree** | interpretable rules, handles interactions | unstable, overfits when deep |
| Bagging | **Random Forest** (compulsory), **Extra Trees** | variance reduction, robust, little tuning | larger files, probabilities less sharp |
| Boosting | **AdaBoost**, **Gradient Boosting**, **XGBoost**, **LightGBM** | best accuracy on tabular data, capture interactions | need tuning, can overfit noisy labels |
| Combination | **Voting**, **Stacking** | combine different model types | only help when members make different errors (section 20) |
""")
code(r"""
THIN = (tr.balls_bowled % 3 == 0).values          # every 3rd ball: neighbouring balls are almost identical, so cross-validation and tuning use this thinned copy for speed
Xtr_t, ytr_t, gtr_t = Xtr[THIN], ytr[THIN], gtr[THIN]
print(f"full training rows: {len(Xtr):,} | thinned copy for CV / tuning: {len(Xtr_t):,}")

def mk(name):
    return {
     "Logistic Regression": (LogisticRegression(max_iter=3000, C=1.0, random_state=RANDOM_STATE), "individual", True),
     "Gaussian Naive Bayes": (GaussianNB(), "individual", True),
     "Decision Tree": (DecisionTreeClassifier(min_samples_leaf=5, random_state=RANDOM_STATE), "individual", False),
     "Random Forest": (RandomForestClassifier(n_estimators=150, min_samples_leaf=10, n_jobs=-1, random_state=RANDOM_STATE), "bagging", False),
     "Extra Trees": (ExtraTreesClassifier(n_estimators=150, min_samples_leaf=10, n_jobs=-1, random_state=RANDOM_STATE), "bagging", False),
     "AdaBoost": (AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE), n_estimators=100, learning_rate=0.5, random_state=RANDOM_STATE), "boosting", False),
     "Gradient Boosting": (GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, subsample=0.8, random_state=RANDOM_STATE), "boosting", False),
     "XGBoost": (XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=4), "boosting", False),
     "LightGBM": (LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1, n_jobs=4), "boosting", False)}[name]

FITTED, VAL_P, ROWS, SCALE = {}, {}, {}, {}
def fit_eval(name, model, family, scale, ready=False):
    t0 = time.time(); pipe = (model if ready else build_cls_pipeline(model, scale=scale)).fit(Xtr, ytr); ft = time.time() - t0      # ready=True: model is already a complete pipeline
    pv = pipe.predict_proba(Xva)[:, 1]; ptr = pipe.predict_proba(Xtr_t)[:, 1]
    FITTED[name], VAL_P[name], SCALE[name] = pipe, pv, scale
    ROWS[name] = dict(family=family, fit_s=ft, train_AUC=roc_auc_score(ytr_t, ptr), **{"val_" + k: v for k, v in cls_metrics(yva, pv).items()})
    print(f"{name:22s} val acc {ROWS[name]['val_Accuracy']:.3f} | AUC {ROWS[name]['val_ROC_AUC']:.3f} | Brier {ROWS[name]['val_Brier']:.3f} | fit {ft:5.1f}s")

for nm in ["Logistic Regression", "Gaussian Naive Bayes", "Decision Tree", "Random Forest", "Extra Trees", "AdaBoost", "Gradient Boosting", "XGBoost", "LightGBM"]:
    m_, fam, sc = mk(nm); fit_eval(nm, m_, fam, sc)
""")

md("# 16. Model Evaluation and Comparison")
code(r"""
metric_cols = ["val_Accuracy", "val_Precision", "val_Recall", "val_F1", "val_ROC_AUC", "val_PR_AUC", "val_Brier", "val_LogLoss"]
cmp_ = pd.DataFrame(ROWS).T
display(cmp_[["family"] + metric_cols + ["train_AUC", "fit_s"]].astype({c: float for c in metric_cols + ["train_AUC", "fit_s"]}).round(3).sort_values("val_ROC_AUC", ascending=False))
order = cmp_.val_ROC_AUC.astype(float).sort_values().index
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
famc = {"individual": C["blue"], "bagging": C["aqua"], "boosting": C["orange"], "voting/stacking": C["violet"]}
for a, c, ttl in zip(ax, ["val_ROC_AUC", "val_F1", "val_Brier"], ["ROC-AUC (higher is better)", "F1 of the 'chase wins' class", "Brier score (lower is better)"]):
    vals = cmp_.loc[order, c].astype(float); a.barh(order, vals, color=[famc[cmp_.loc[o, "family"]] for o in order]); a.set(title=ttl, xlabel=c.replace("val_", ""))
    lo_, hi_ = vals.min(), vals.max(); a.set_xlim(max(0, lo_ - (hi_ - lo_) * .6), hi_ + (hi_ - lo_) * .25)
finish("09_individual_model_comparison", "Validation comparison of the first eleven models (colour = family)")
""")
code(r"""
best_now = cmp_.val_ROC_AUC.astype(float).idxmax()
fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
for nm, pv in VAL_P.items():
    f_, t_, _ = roc_curve(yva, pv); ax[0].plot(f_, t_, lw=1.6, label=f"{nm} ({roc_auc_score(yva, pv):.3f})")
    p_, r_, _ = precision_recall_curve(yva, pv); ax[1].plot(r_, p_, lw=1.6)
ax[0].plot([0, 1], [0, 1], "--", color=C["gray"]); ax[0].set(title="ROC curves (validation)", xlabel="false positive rate", ylabel="true positive rate"); ax[0].legend(fontsize=7)
ax[1].axhline(yva.mean(), color=C["gray"], ls="--"); ax[1].set(title="Precision-recall curves (validation)", xlabel="recall", ylabel="precision")
ConfusionMatrixDisplay(confusion_matrix(yva, VAL_P[best_now] > .5), display_labels=["chase loses", "chase wins"]).plot(ax=ax[2], cmap="Blues", colorbar=False); ax[2].grid(False); ax[2].set_title(f"Confusion matrix (validation): {best_now}")
finish("10_roc_pr_confusion")
R["individual_val"] = {k: {kk: (float(vv) if kk != "family" else vv) for kk, vv in v.items()} for k, v in ROWS.items()}
say(f"**Interpretation.** All models beat the baselines (rule baseline ROC-AUC {BASE_VAL.loc['Rule: current rate vs required rate','ROC_AUC']:.3f}). The best first-round model by ROC-AUC is **{best_now}** ({cmp_.loc[best_now,'val_ROC_AUC']:.3f}); "
    f"the spread between the first and the last model is {cmp_.val_ROC_AUC.astype(float).max()-cmp_.val_ROC_AUC.astype(float).min():.3f} AUC. Naive Bayes is clearly weakest (it assumes independent features, which the chase ratios violate). "
    "Training AUC far above validation AUC (see the table) flags **overfitting**, most visibly for the decision tree and the random forest.")
""")
code(r"""
# metrics by STAGE of the chase: the same model is far more certain late in the innings
stage_edges = [0, 6, 12, 18, 24, 30, 36, 48, 60, 72, 84, 96, 108, 120]
def by_stage(pv, y, balls):
    out = []
    for lo, hi in zip(stage_edges[:-1], stage_edges[1:]):
        m = (balls >= lo) & (balls < hi)
        if m.sum() > 50 and y[m].nunique() > 1: out.append(dict(over_mid=(lo + hi) / 12, acc=accuracy_score(y[m], pv[m] > .5), auc=roc_auc_score(y[m], pv[m]), n=int(m.sum())))
    return pd.DataFrame(out)
bv = va.balls_bowled.values
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
for nm, col in [(best_now, C["orange"]), ("Logistic Regression", C["blue"])]:
    s = by_stage(VAL_P[nm], yva.reset_index(drop=True), bv); ax[0].plot(s.over_mid, s.acc, marker="o", color=col, label=nm); ax[1].plot(s.over_mid, s.auc, marker="o", color=col, label=nm)
s = by_stage(BASE["Rule: current rate vs required rate"], yva.reset_index(drop=True), bv); ax[0].plot(s.over_mid, s.acc, marker="o", color=C["gray"], ls="--", label="rule baseline"); ax[1].plot(s.over_mid, s.auc, marker="o", color=C["gray"], ls="--", label="rule baseline")
ax[0].set(title="Accuracy by stage of the chase", xlabel="over", ylabel="accuracy", ylim=(0.4, 1)); ax[1].set(title="ROC-AUC by stage of the chase", xlabel="over", ylabel="ROC-AUC", ylim=(0.4, 1)); ax[0].legend(fontsize=8)
finish("11_accuracy_by_over")
sb = by_stage(VAL_P[best_now], yva.reset_index(drop=True), bv)
R["stage_val"] = dict(model=best_now, rows=sb.round(4).to_dict("records"))
say(f"**Interpretation.** Accuracy of {best_now} rises from {sb.acc.iloc[0]:.2f} in the first overs (close to a coin flip, nothing is decided yet) to {sb.acc.iloc[-1]:.2f} in the last over. The overall average (about {ROWS[best_now]['val_Accuracy']:.2f}) therefore hides the part that matters: "
    "**the model only 'knows' who will win once the match has taken shape**, which is exactly how cricket works.")
""")

md("# 17. Cross-Validation")
md(r"""
Ordinary shuffled K-fold would put balls of the same match into training and validation folds (leakage, see section 12). **`GroupKFold(5)` with `match_id` as the group** keeps every match entirely in one fold. Scores are accuracy, F1, ROC-AUC and negative log-loss on the thinned training data.
""")
code(r"""
gkf = GroupKFold(n_splits=5)
SCORING = {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc", "neg_log_loss": "neg_log_loss"}
CV = {}
for nm in ["Logistic Regression", "Gaussian Naive Bayes", "Decision Tree", "Random Forest", "Extra Trees", "AdaBoost", "Gradient Boosting", "XGBoost", "LightGBM"]:
    m_, fam, sc = mk(nm); t0 = time.time()
    r_ = cross_validate(build_cls_pipeline(m_, scale=sc), Xtr_t, ytr_t, groups=gtr_t, cv=gkf, scoring=SCORING, n_jobs=1)
    CV[nm] = dict(acc=r_["test_accuracy"].mean(), acc_std=r_["test_accuracy"].std(), f1=r_["test_f1"].mean(), auc=r_["test_roc_auc"].mean(), auc_std=r_["test_roc_auc"].std(), ll=-r_["test_neg_log_loss"].mean(), fold_auc=r_["test_roc_auc"].tolist())
    print(f"{nm:22s} CV acc {CV[nm]['acc']:.3f} +/- {CV[nm]['acc_std']:.3f} | AUC {CV[nm]['auc']:.3f} +/- {CV[nm]['auc_std']:.3f} | {time.time()-t0:.0f}s")
cvt = pd.DataFrame(CV).T[["acc", "acc_std", "f1", "auc", "auc_std", "ll"]].astype(float)
cvt["val_AUC"] = [ROWS[k]["val_ROC_AUC"] for k in cvt.index]
display(cvt.round(3).sort_values("auc", ascending=False))
fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
ax[0].boxplot([CV[k]["fold_auc"] for k in cvt.index], tick_labels=list(cvt.index), vert=False); ax[0].set(title="ROC-AUC across the 5 match-grouped folds", xlabel="ROC-AUC")
ax[1].scatter(cvt.auc, cvt.val_AUC, color=C["orange"]); lim = [min(cvt.auc.min(), cvt.val_AUC.min()) - .01, max(cvt.auc.max(), cvt.val_AUC.max()) + .01]; ax[1].plot(lim, lim, "--", color=C["gray"])
for k, r_ in cvt.iterrows(): ax[1].annotate(k, (r_.auc, r_.val_AUC), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax[1].set(title="Cross-validation AUC vs validation AUC", xlabel="mean CV ROC-AUC", ylabel="validation ROC-AUC (later matches)")
finish("12_cross_validation")
R["cv"] = {k: {kk: (vv if kk == "fold_auc" else float(vv)) for kk, vv in v.items()} for k, v in CV.items()}
say(f"**Interpretation.** Cross-validated AUCs are within {abs(cvt.auc-cvt.val_AUC).max():.3f} of the validation AUCs, and fold-to-fold standard deviations are small ({cvt.auc_std.min():.3f} to {cvt.auc_std.max():.3f}), so the ranking of the models is stable and not an accident of one split. "
    "Where validation (later matches) is slightly lower than CV, the cause is **drift**: later seasons are not exchangeable with earlier ones.")
""")
code(r"""
lc_pipe = build_cls_pipeline(mk("LightGBM")[0], scale=False)
sizes, trs, vas = learning_curve(lc_pipe, Xtr_t, ytr_t, groups=gtr_t, cv=GroupKFold(4), train_sizes=[.1, .25, .5, .75, 1.0], scoring="roc_auc", n_jobs=1)
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.plot(sizes, trs.mean(1), marker="o", color=C["blue"], label="training AUC"); ax.plot(sizes, vas.mean(1), marker="o", color=C["orange"], label="cross-validated AUC")
ax.fill_between(sizes, vas.mean(1) - vas.std(1), vas.mean(1) + vas.std(1), color=C["orange"], alpha=.15); ax.set(title="Learning curve (LightGBM, match-grouped CV)", xlabel="training rows", ylabel="ROC-AUC"); ax.legend()
finish("13_learning_curve")
R["learning_curve"] = dict(sizes=sizes.tolist(), train=trs.mean(1).tolist(), cv=vas.mean(1).tolist())
say(f"**Interpretation.** The cross-validated AUC rises from {vas.mean(1)[0]:.3f} to {vas.mean(1)[-1]:.3f} as data grows and is flattening; the gap to the training AUC ({trs.mean(1)[-1]:.3f}) shows moderate variance. More matches (more seasons) would help a little, more rows of the same matches would not.")
""")

md("# 18. Hyper-parameter Tuning (GridSearchCV and RandomizedSearchCV)")
md(r"""
Searches use **only the training matches** (thinned), `GroupKFold(3)` by match, and **log-loss** as the score, because the product is a *probability* and log-loss rewards honest probabilities. `GridSearchCV` is used for the two cheap models (Logistic Regression, Decision Tree),
`RandomizedSearchCV` for the large ensembles whose full grids would be too expensive. The validation and test matches are never used here.
""")
code(r"""
gk3 = GroupKFold(n_splits=3)
SPACES = {
 "Logistic Regression": ("grid", dict(model__C=[0.01, 0.1, 1, 10, 100])),
 "Decision Tree": ("grid", dict(model__max_depth=[6, 10, 14, 20], model__min_samples_leaf=[5, 20, 50, 100])),
 "Random Forest": ("random", dict(model__n_estimators=[150, 250], model__max_depth=[10, 16, 24, None], model__min_samples_leaf=[5, 10, 20, 40], model__max_features=[0.3, 0.5, "sqrt"]), 8),
 "Gradient Boosting": ("random", dict(model__n_estimators=[100, 200], model__learning_rate=[0.05, 0.1], model__max_depth=[3, 4, 5], model__min_samples_leaf=[20, 50, 100], model__subsample=[0.6, 0.8]), 6),
 "XGBoost": ("random", dict(model__n_estimators=[200, 400, 600], model__learning_rate=[0.02, 0.05, 0.1], model__max_depth=[3, 4, 6, 8], model__subsample=[0.6, 0.8, 1.0], model__colsample_bytree=[0.5, 0.8, 1.0],
                            model__min_child_weight=[1, 5, 20], model__reg_lambda=[1, 5, 20]), 14),
 "LightGBM": ("random", dict(model__n_estimators=[200, 400, 600], model__learning_rate=[0.02, 0.05, 0.1], model__num_leaves=[15, 31, 63], model__min_child_samples=[20, 50, 100],
                             model__subsample=[0.6, 0.8, 1.0], model__colsample_bytree=[0.5, 0.8, 1.0], model__reg_lambda=[0, 5, 20]), 14)}
TUNED, TUNE = {}, {}
for nm, spec in SPACES.items():
    m_, fam, sc = mk(nm); pipe = build_cls_pipeline(m_, scale=sc); t0 = time.time()
    kw = dict(cv=gk3, scoring="neg_log_loss", n_jobs=1, refit=True)
    s = GridSearchCV(pipe, spec[1], **kw) if spec[0] == "grid" else RandomizedSearchCV(pipe, spec[1], n_iter=spec[2], random_state=RANDOM_STATE, **kw)
    s.fit(Xtr_t, ytr_t, groups=gtr_t)
    best = {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in s.best_params_.items()}
    best_model = clone(m_).set_params(**best)
    fit_eval(nm + " (tuned)", best_model, fam, sc)                           # refit on ALL training rows, scored on validation
    TUNE[nm] = dict(search=spec[0], n_candidates=int(len(s.cv_results_["params"])), search_s=time.time() - t0, best_CV_logloss=float(-s.best_score_), best_params={k: (None if v is None else v) for k, v in best.items()},
                    val_AUC_default=ROWS[nm]["val_ROC_AUC"], val_AUC_tuned=ROWS[nm + " (tuned)"]["val_ROC_AUC"], val_LL_default=ROWS[nm]["val_LogLoss"], val_LL_tuned=ROWS[nm + " (tuned)"]["val_LogLoss"])
    print(f"   best CV log-loss {TUNE[nm]['best_CV_logloss']:.4f} | params {best}")
tt = pd.DataFrame(TUNE).T[["search", "n_candidates", "search_s", "best_CV_logloss", "val_AUC_default", "val_AUC_tuned", "val_LL_default", "val_LL_tuned"]]
display(tt.astype({c: float for c in tt.columns if c != "search"}).round(4))
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(15, 4.4)); xx = np.arange(len(TUNE))
ax[0].bar(xx - .2, [TUNE[k]["val_AUC_default"] for k in TUNE], .4, label="default", color=C["gray"]); ax[0].bar(xx + .2, [TUNE[k]["val_AUC_tuned"] for k in TUNE], .4, label="tuned", color=C["orange"])
ax[0].set_xticks(xx); ax[0].set_xticklabels(list(TUNE), rotation=25, ha="right"); ax[0].set(title="Validation ROC-AUC: default vs tuned", ylim=(min(TUNE[k]["val_AUC_default"] for k in TUNE) - .02, None)); ax[0].legend()
ax[1].bar(xx - .2, [TUNE[k]["val_LL_default"] for k in TUNE], .4, label="default", color=C["gray"]); ax[1].bar(xx + .2, [TUNE[k]["val_LL_tuned"] for k in TUNE], .4, label="tuned", color=C["blue"])
ax[1].set_xticks(xx); ax[1].set_xticklabels(list(TUNE), rotation=25, ha="right"); ax[1].set(title="Validation log-loss: default vs tuned (lower is better)"); ax[1].legend()
finish("14_hyperparameter_tuning")
R["tuning"] = {k: {kk: (vv if kk in ("search", "best_params") else float(vv)) for kk, vv in v.items()} for k, v in TUNE.items()}
gain = {k: TUNE[k]["val_LL_default"] - TUNE[k]["val_LL_tuned"] for k in TUNE}; bg = max(gain, key=gain.get)
say(f"**Interpretation.** Tuning helps most for **{bg}** (log-loss {TUNE[bg]['val_LL_default']:.4f} -> {TUNE[bg]['val_LL_tuned']:.4f}). For the others, the gains are small or negative on the later validation matches: the defaults were already reasonable, and the search optimises *cross-validated* log-loss on earlier matches, "
    "which does not guarantee better scores on later ones. This is reported rather than hidden: a tuned model is only preferred if it also holds up on validation.")
""")

md("# 19. Ensemble Learning")
md(r"""
Ensembles tried: **bagging** (Random Forest, Extra Trees), **boosting** (AdaBoost, Gradient Boosting, XGBoost, LightGBM) and two **model-combination** schemes built from the tuned members:
**Voting** (soft: average of the probabilities of Logistic Regression, Random Forest, XGBoost, LightGBM) and **Stacking** (the same four as base learners, a logistic regression as meta-learner trained on out-of-fold probabilities; the folds are *contiguous blocks of the time-ordered rows*, i.e. almost never splitting a match).
""")
code(r"""
def tuned_model(nm): return clone(mk(nm)[0]).set_params(**TUNE[nm]["best_params"])
members = [("lr", build_cls_pipeline(tuned_model("Logistic Regression"), scale=True)), ("rf", build_cls_pipeline(tuned_model("Random Forest"), scale=False)),
           ("xgb", build_cls_pipeline(tuned_model("XGBoost"), scale=False)), ("lgbm", build_cls_pipeline(tuned_model("LightGBM"), scale=False))]
fit_eval("Voting (LR+RF+XGB+LGBM)", VotingClassifier(members, voting="soft", n_jobs=1), "voting/stacking", False, ready=True)
fit_eval("Stacking (LR+RF+XGB+LGBM, LR meta)", StackingClassifier(members, final_estimator=LogisticRegression(max_iter=2000), cv=KFold(5, shuffle=False), stack_method="predict_proba", n_jobs=1), "voting/stacking", False, ready=True)
""")
code(r"""
ALL = pd.DataFrame(ROWS).T
for c in metric_cols + ["train_AUC", "fit_s"]: ALL[c] = ALL[c].astype(float)
show = ALL[["family"] + metric_cols + ["fit_s"]].sort_values("val_ROC_AUC", ascending=False)
display(show.round(3))
famc = {"individual": C["blue"], "bagging": C["aqua"], "boosting": C["orange"], "voting/stacking": C["violet"]}
o2 = ALL.val_LogLoss.sort_values(ascending=False).index
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
ax[0].barh(o2, ALL.loc[o2, "val_LogLoss"], color=[famc[ALL.loc[o, "family"]] for o in o2]); ax[0].set(title="Validation log-loss (lower is better)", xlabel="log-loss", xlim=(ALL.val_LogLoss.min() - .02, ALL.val_LogLoss.max() + .01))
o3 = ALL.val_ROC_AUC.sort_values().index
ax[1].barh(o3, ALL.loc[o3, "val_ROC_AUC"], color=[famc[ALL.loc[o, "family"]] for o in o3]); ax[1].set(title="Validation ROC-AUC (higher is better)", xlabel="ROC-AUC", xlim=(ALL.val_ROC_AUC.min() - .01, ALL.val_ROC_AUC.max() + .005))
from matplotlib.patches import Patch
ax[1].legend(handles=[Patch(color=v, label=k) for k, v in famc.items()], loc="lower right", fontsize=8)
finish("15_all_models_comparison")
R["all_val"] = {k: {kk: (float(vv) if kk != "family" else vv) for kk, vv in v.items()} for k, v in ALL.to_dict("index").items()}
ind = ALL[ALL.family == "individual"]; ens = ALL[ALL.family != "individual"]
say(f"**Interpretation.** Ensembles beat the single models: best individual validation AUC {ind.val_ROC_AUC.max():.3f} ({ind.val_ROC_AUC.idxmax()}) vs best ensemble {ens.val_ROC_AUC.max():.3f} ({ens.val_ROC_AUC.idxmax()}), and log-loss {ind.val_LogLoss.min():.3f} vs {ens.val_LogLoss.min():.3f}. "
    "Differences among the best boosting models and the voting / stacking ensembles are tiny (third decimal), well inside the fold-to-fold noise, so the choice between them is made on other criteria in section 23 (probability quality, size, speed, interpretability).")
""")

md("# 20. Model Diversity")
md(r"""
An ensemble only helps if its members **make different mistakes**. Diversity can come from different **algorithms** (linear vs tree), different **data** (bootstrap samples in bagging), different **features** (`max_features`) or different **hyper-parameters / seeds**. It is measured here on the validation matches with the **error correlation** (do two models fail on the same states?), the **disagreement rate** and the **oracle accuracy** (a state counts as solvable if at least one member is right).
""")
code(r"""
div_names = ["Logistic Regression", "Decision Tree", "Random Forest (tuned)", "Extra Trees", "AdaBoost", "Gradient Boosting (tuned)", "XGBoost (tuned)", "LightGBM (tuned)"]
yv = yva.values
ERR = pd.DataFrame({n.split(" (")[0]: ((VAL_P[n] > .5).astype(int) != yv).astype(int) for n in div_names})
ec = ERR.corr(); dis = pd.DataFrame({a: {b: float(((VAL_P[div_names[i]] > .5) != (VAL_P[div_names[j]] > .5)).mean()) for j, b in enumerate(ERR.columns)} for i, a in enumerate(ERR.columns)})
rf2 = build_cls_pipeline(clone(mk("Random Forest")[0]).set_params(random_state=7), scale=False).fit(Xtr, ytr); e_seed = ((rf2.predict_proba(Xva)[:, 1] > .5).astype(int) != yv).astype(int)
seed_corr = float(np.corrcoef(e_seed, ERR["Random Forest"])[0, 1])
fig, ax = plt.subplots(1, 2, figsize=(16, 6.2))
sns.heatmap(ec, annot=True, fmt=".2f", cmap="rocket_r", vmin=.5, vmax=1, ax=ax[0], linewidths=.3, cbar_kws={"label": "error correlation"}); ax[0].set_title("Do members fail on the same states? (error correlation)")
sns.heatmap(dis, annot=True, fmt=".3f", cmap="mako_r", ax=ax[1], linewidths=.3, cbar_kws={"label": "share of states with different class"}); ax[1].set_title("Disagreement rate between members")
finish("16_model_diversity")
ens_acc = {k: ALL.loc[k, "val_Accuracy"] for k in ["Voting (LR+RF+XGB+LGBM)", "Stacking (LR+RF+XGB+LGBM, LR meta)"]}
mem = ["Logistic Regression", "Random Forest (tuned)", "XGBoost (tuned)", "LightGBM (tuned)"]
mem_acc = float(np.mean([ALL.loc[k, "val_Accuracy"] for k in mem]))
oracle = float((ERR[[m.split(" (")[0] for m in mem]].min(axis=1) == 0).mean())
off = ec.values[np.triu_indices(len(ec), 1)]
R["diversity"] = dict(mean_error_corr=float(off.mean()), min_error_corr=float(off.min()), max_error_corr=float(off.max()), seed_only_corr=seed_corr, oracle_accuracy=oracle, mean_member_accuracy=mem_acc, ensemble_accuracy=ens_acc,
                      lr_vs_trees=float(ec.loc["Logistic Regression", ["Random Forest", "XGBoost", "LightGBM"]].mean()))
say(f"**Interpretation.** Error correlations are high (mean {off.mean():.2f}, range {off.min():.2f} to {off.max():.2f}): the members fail on mostly the same states, namely genuinely **unpredictable** moments (a sudden collapse, a miracle over). "
    f"The two forests that differ only in their random seed correlate {seed_corr:.2f}, the 'no diversity' reference. The linear model is the most different member (mean correlation with the tree models {R['diversity']['lr_vs_trees']:.2f}). "
    f"An oracle that always picks a right member would reach {oracle*100:.1f} % accuracy against {mem_acc*100:.1f} % for the average member, but a *vote* only reaches {max(ens_acc.values())*100:.1f} %: combining helps little when errors overlap this much, as observed in section 19.")
""")
