from nbhelp import md, code

md(r"""
# 20b. Selecting the final classification model (validation only)
The final model is chosen on the **validation matches** (never the test set). Primary criterion: **log-loss** (quality of the probabilities, which is what the product shows); secondary: ROC-AUC, Brier score, size and speed.
""")
code(r"""
cand = ALL.copy()
cand["rank_logloss"] = cand.val_LogLoss.rank(); cand["rank_auc"] = cand.val_ROC_AUC.rank(ascending=False); cand["rank_brier"] = cand.val_Brier.rank()
cand["avg_rank"] = cand[["rank_logloss", "rank_auc", "rank_brier"]].mean(axis=1)
display(cand.sort_values("avg_rank")[["family", "val_Accuracy", "val_F1", "val_ROC_AUC", "val_LogLoss", "val_Brier", "fit_s", "avg_rank"]].round(4).head(8))
top = cand.sort_values("avg_rank").index[:3].tolist()
# among the models within 0.002 log-loss of the best one, prefer the simplest (smaller, faster, easier to explain)
best_ll = cand.val_LogLoss.min(); near = cand[cand.val_LogLoss <= best_ll + 0.002].sort_values("fit_s")
FINAL_CLS = near.index[0] if near.index[0] not in ("Naive Bayes",) else cand.val_LogLoss.idxmin()
R["final_cls"] = dict(name=FINAL_CLS, rule="lowest validation log-loss; ties within 0.002 resolved in favour of the faster / simpler model", top3_by_avg_rank=top, near_best=near.index.tolist())
say(f"**Decision.** Lowest validation log-loss: **{cand.val_LogLoss.idxmin()}** ({best_ll:.4f}). Models within 0.002 of it: {', '.join(near.index)}. Rule: take the simplest/fastest of these, so the final model is **{FINAL_CLS}**.")
""")

md("# 21. Feature Importance and Explainability")
md(r"""
Three views: **permutation importance** (how much does the validation score fall when one feature is shuffled; model-agnostic), **SHAP** values (how each feature pushes an individual prediction, for the tuned LightGBM) and **partial dependence** (average effect of one feature).
""")
code(r"""
expl_name = "LightGBM (tuned)"
ep = FITTED[expl_name]
sub = np.random.RandomState(1).choice(len(Xva), 6000, replace=False)
Xs, ys = Xva.iloc[sub], yva.iloc[sub]
Fs = ep.named_steps["builder"].transform(Xs)
perm = permutation_importance(Pipeline([("prep", ep.named_steps["prep"]), ("model", ep.named_steps["model"])]), Fs, ys, scoring="neg_log_loss", n_repeats=5, random_state=RANDOM_STATE, n_jobs=1)
pi = pd.Series(perm.importances_mean, index=Fs.columns).sort_values(ascending=False)
pis = pd.Series(perm.importances_std, index=Fs.columns).reindex(pi.index)
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(pi.index[:14][::-1], pi.values[:14][::-1], xerr=pis.values[:14][::-1], color=C["orange"]); ax.set(title=f"Permutation importance ({expl_name}, validation)", xlabel="increase in log-loss when the feature is shuffled")
finish("17_permutation_importance")
R["permutation"] = pi.round(5).head(15).to_dict()
say(f"**Interpretation.** The score collapses when `{pi.index[0]}`, `{pi.index[1]}` or `{pi.index[2]}` is shuffled: the model relies on the **chase arithmetic**, as a cricket analyst would. The stage of the innings (`phase`) adds little on top of them, and team and ground identity are not model inputs (section 11 showed they hurt on later matches).")
""")
code(r"""
Xt = ep.named_steps["prep"].transform(Fs); fn = ep.named_steps["prep"].get_feature_names_out()
fn = [f.replace("num__", "").replace("cat__", "") for f in fn]
expl = shap.TreeExplainer(ep.named_steps["model"])
sv = expl.shap_values(Xt[:2000])
sv = sv[1] if isinstance(sv, list) else sv
plt.figure(figsize=(9, 6)); shap.summary_plot(sv, Xt[:2000], feature_names=fn, max_display=14, show=False)
plt.title("SHAP summary: effect of each feature on the chase-win log-odds"); finish("18_shap_summary")
mean_abs = pd.Series(np.abs(sv).mean(0), index=fn).sort_values(ascending=False)
R["shap_top"] = mean_abs.head(12).round(4).to_dict()
say(f"**Interpretation.** SHAP agrees with the permutation ranking (top: {', '.join(mean_abs.index[:4])}). Red points (high feature value) of `runs_left` and `rrr` sit on the negative side (they lower the win chance), and high `wickets_left` / `resources_left` raise it: the direction of every effect is the one cricket logic predicts, which makes the model defensible.")
""")
code(r"""
from sklearn.inspection import PartialDependenceDisplay
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
Fpd = Fs.copy(); Fpd[ChaseFeatureBuilder.NUM] = Fpd[ChaseFeatureBuilder.NUM].astype(float)
PartialDependenceDisplay.from_estimator(Pipeline([("prep", ep.named_steps["prep"]), ("model", ep.named_steps["model"])]), Fpd, ["rrr", "wickets_left", "form_vs_crr"], ax=ax, line_kw={"color": C["blue"]})
for a in ax: a.set_ylabel("average P(win)")
finish("19_partial_dependence", "Partial dependence of the chase-win probability")
say("**Interpretation.** Win probability falls smoothly as the required rate rises, rises with wickets in hand, and rises with recent momentum (`form_vs_crr` > 0: scoring faster than the innings average). All three effects are monotone and plausible.")
""")

md("# 22. Error Analysis")
code(r"""
fp = FITTED[FINAL_CLS]; pv = VAL_P[FINAL_CLS]
V = va.copy(); V["p"] = pv; V["pred"] = (pv >= .5).astype(int); V["wrong"] = (V.pred != V.chase_win).astype(int); V["conf"] = np.abs(V.p - .5) * 2
V["over"] = V.balls_bowled // 6 + 1
cm = confusion_matrix(V.chase_win, V.pred); tn, fpn, fnn, tpn = cm.ravel()
print(f"validation confusion matrix of {FINAL_CLS}: TN {tn} FP {fpn} FN {fnn} TP {tpn}")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
V.groupby("over").wrong.mean().plot(ax=ax[0], marker="o", color=C["red"]); ax[0].set(title="Error rate by over", ylabel="share misclassified", xlabel="over")
V.groupby(pd.cut(V.conf, [0, .2, .4, .6, .8, 1.0], include_lowest=True)).wrong.agg(["mean", "count"])["mean"].plot(kind="bar", ax=ax[1], color=C["violet"]); ax[1].set(title="Error rate by model confidence", xlabel="confidence |2p - 1|", ylabel="share misclassified"); ax[1].tick_params(axis="x", rotation=20)
V.groupby("batting_team").wrong.mean().sort_values().plot(kind="barh", ax=ax[2], color=C["orange"]); ax[2].set(title="Error rate by chasing team", xlabel="share misclassified")
finish("20_error_analysis")
mw_ = V.groupby("match_id").agg(date=("date", "first"), bat=("batting_team", "first"), bowl=("bowling_team", "first"), win=("chase_win", "first"), lowest=("p", "min"), highest=("p", "max"))
swing = mw_[((mw_.win == 1) & (mw_.lowest < .1)) | ((mw_.win == 0) & (mw_.highest > .9))].sort_values("date")
display(swing.assign(date=swing.date.dt.date).head(8))
hi_conf_wrong = V[(V.conf > .8) & (V.wrong == 1)]
R["error_analysis"] = dict(confusion=dict(TN=int(tn), FP=int(fpn), FN=int(fnn), TP=int(tpn)), by_over_error=V.groupby("over").wrong.mean().round(4).to_dict(),
                           by_confidence=V.groupby(pd.cut(V.conf, [0, .2, .4, .6, .8, 1.0], include_lowest=True)).wrong.mean().round(4).rename(lambda i: str(i)).to_dict(),
                           matches_with_big_swing=int(len(swing)), val_matches=int(len(mw_)), high_confidence_errors=int(len(hi_conf_wrong)), high_confidence_states=int((V.conf > .8).sum()))
say(f"**Interpretation.** Errors are concentrated in the early overs and in low-confidence states (nothing is decided yet), which is **honest uncertainty**, not a defect. Only {len(hi_conf_wrong)} of {(V.conf>.8).sum()} high-confidence states "
    f"({len(hi_conf_wrong)/max((V.conf>.8).sum(),1)*100:.1f} %) are wrong. {len(swing)} of {len(mw_)} validation matches contain a **comeback**: the eventual winner was given under 10 % at some stage; these are cricket's genuinely unpredictable moments (a 20-run over, a hat-trick) "
    "that no ball-state model can foresee. Limits: no information on who is batting or bowling (player quality), pitch, dew or weather.")
""")

md("# 23. Probability Calibration")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for nm, col in [(FINAL_CLS, C["orange"]), ("Logistic Regression", C["blue"]), ("Random Forest (tuned)", C["aqua"]), ("Gaussian Naive Bayes", C["gray"])]:
    fr, mp = calibration_curve(yva, VAL_P[nm], n_bins=10, strategy="quantile"); ax[0].plot(mp, fr, marker="o", color=col, label=f"{nm} (Brier {brier_score_loss(yva, VAL_P[nm]):.3f})")
ax[0].plot([0, 1], [0, 1], "--", color="black", lw=1); ax[0].set(title="Reliability diagram (validation)", xlabel="predicted probability", ylabel="observed win rate"); ax[0].legend(fontsize=8)
ax[1].hist(VAL_P[FINAL_CLS], bins=30, color=C["orange"], edgecolor="white"); ax[1].set(title=f"Distribution of predicted probabilities ({FINAL_CLS})", xlabel="P(chasing team wins)", ylabel="states")
finish("21_calibration")
ece = lambda p, y: float(np.mean([abs(y[(p >= lo) & (p < hi + (hi == 1))].mean() - p[(p >= lo) & (p < hi + (hi == 1))].mean()) * ((p >= lo) & (p < hi + (hi == 1))).mean() for lo, hi in zip(np.linspace(0, .9, 10), np.linspace(.1, 1, 10)) if ((p >= lo) & (p < hi + (hi == 1))).any()]) * 10)
R["calibration"] = {nm: dict(brier=float(brier_score_loss(yva, VAL_P[nm])), ece=ece(VAL_P[nm], yva.values)) for nm in [FINAL_CLS, "Logistic Regression", "Random Forest (tuned)", "Gaussian Naive Bayes"]}
say(f"**Interpretation.** A well-calibrated model lies on the diagonal: when it says 70 % the chasing team wins about 70 % of the time. The final model's expected calibration error is {R['calibration'][FINAL_CLS]['ece']:.3f}; "
    "Naive Bayes is over-confident (S-shaped curve), which is why accuracy or AUC alone would not be enough to choose a model that shows probabilities to users.")
""")

md(r"""
# 24. Final Fit and One-Time Test Evaluation (classification)
Every selectable model is **re-fitted on all learning matches (train + validation = 80 %)** with the hyper-parameters found earlier, then evaluated **once** on the untouched 20 % test matches (the most recent ones).
""")
code(r"""
EXPORT_CLS = {  # id -> (display name, family, fitted-on-train pipeline template)
 "logreg": ("Logistic Regression", "linear", "Logistic Regression"), "naive_bayes": ("Gaussian Naive Bayes", "probabilistic", "Gaussian Naive Bayes"),
 "decision_tree": ("Decision Tree", "tree", "Decision Tree"), "random_forest": ("Random Forest (tuned)", "bagging", "Random Forest (tuned)"),
 "extra_trees": ("Extra Trees", "bagging", "Extra Trees"), "adaboost": ("AdaBoost", "boosting", "AdaBoost"),
 "gradient_boosting": ("Gradient Boosting (tuned)", "boosting", "Gradient Boosting (tuned)"), "xgboost": ("XGBoost (tuned)", "boosting", "XGBoost (tuned)"),
 "lightgbm": ("LightGBM (tuned)", "boosting", "LightGBM (tuned)"), "voting": ("Voting ensemble", "ensemble", "Voting (LR+RF+XGB+LGBM)"), "stacking": ("Stacking ensemble", "ensemble", "Stacking (LR+RF+XGB+LGBM, LR meta)")}
FINAL_ID = next(k for k, v in EXPORT_CLS.items() if v[2] == FINAL_CLS)
CLS_FINAL, CLS_TEST, CLS_FIT_S = {}, {}, {}
for mid, (nm, fam, key) in EXPORT_CLS.items():
    t0 = time.time(); p_ = clone(FITTED[key]).fit(Xtv, ytv); CLS_FIT_S[mid] = time.time() - t0
    CLS_FINAL[mid] = p_; CLS_TEST[mid] = cls_metrics(yte, p_.predict_proba(Xte)[:, 1])
    print(f"{nm:28s} test acc {CLS_TEST[mid]['Accuracy']:.3f} | F1 {CLS_TEST[mid]['F1']:.3f} | AUC {CLS_TEST[mid]['ROC_AUC']:.3f} | Brier {CLS_TEST[mid]['Brier']:.3f}")
TB = pd.DataFrame(CLS_TEST).T
base_test = {"Majority class": cls_metrics(yte, DummyClassifier(strategy="most_frequent").fit(Xtv, ytv).predict_proba(Xte)[:, 1]),
             "Rule: current rate vs required rate": None}
Ft = ChaseFeatureBuilder().fit(Xtv).transform(Xte)
rule_te = 1 / (1 + np.exp(-(Ft.crr.values - Ft.rrr.values) * 0.45 - (Ft.wickets_left.values - 5) * 0.2)); base_test["Rule: current rate vs required rate"] = cls_metrics(yte, rule_te)
display(TB.rename(index={k: EXPORT_CLS[k][0] for k in TB.index}).round(3)); display(pd.DataFrame(base_test).T.round(3))
R["cls_test"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in CLS_TEST.items()}; R["cls_test_baselines"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in base_test.items()}
R["final_cls"]["id"] = FINAL_ID
""")
code(r"""
pt = CLS_FINAL[FINAL_ID].predict_proba(Xte)[:, 1]
fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
f_, t_, _ = roc_curve(yte, pt); ax[0].plot(f_, t_, color=C["orange"], lw=2, label=f"{EXPORT_CLS[FINAL_ID][0]} (AUC {roc_auc_score(yte, pt):.3f})")
fr_, tr_, _ = roc_curve(yte, rule_te); ax[0].plot(fr_, tr_, color=C["gray"], ls="--", label=f"rule baseline ({roc_auc_score(yte, rule_te):.3f})"); ax[0].plot([0, 1], [0, 1], ":", color="black"); ax[0].set(title="ROC curve (test)", xlabel="false positive rate", ylabel="true positive rate"); ax[0].legend(fontsize=8)
p_, r_, _ = precision_recall_curve(yte, pt); ax[1].plot(r_, p_, color=C["orange"], lw=2); ax[1].axhline(yte.mean(), ls="--", color=C["gray"]); ax[1].set(title="Precision-recall curve (test)", xlabel="recall", ylabel="precision")
ConfusionMatrixDisplay(confusion_matrix(yte, pt >= .5), display_labels=["chase loses", "chase wins"]).plot(ax=ax[2], cmap="Blues", colorbar=False); ax[2].grid(False); ax[2].set_title("Confusion matrix (test)")
fr, mp = calibration_curve(yte, pt, n_bins=10, strategy="quantile"); ax[3].plot(mp, fr, marker="o", color=C["orange"]); ax[3].plot([0, 1], [0, 1], "--", color="black"); ax[3].set(title="Reliability (test)", xlabel="predicted", ylabel="observed")
finish("22_final_test_evaluation", f"Final classification model on the untouched test matches: {EXPORT_CLS[FINAL_ID][0]}")
bt = by_stage(pt, yte.reset_index(drop=True), te.balls_bowled.values); R["stage_test"] = bt.round(4).to_dict("records")
R["cls_gap"] = dict(val_auc=float(ALL.loc[FINAL_CLS, "val_ROC_AUC"]), test_auc=float(CLS_TEST[FINAL_ID]["ROC_AUC"]), val_acc=float(ALL.loc[FINAL_CLS, "val_Accuracy"]), test_acc=float(CLS_TEST[FINAL_ID]["Accuracy"]))
m = CLS_TEST[FINAL_ID]
say(f"**Result.** On {len(test_ids)} unseen, most recent matches ({len(te):,} states) the final model reaches **accuracy {m['Accuracy']:.3f}, precision {m['Precision']:.3f}, recall {m['Recall']:.3f}, F1 {m['F1']:.3f}, ROC-AUC {m['ROC_AUC']:.3f}** (Brier {m['Brier']:.3f}); "
    f"the rule baseline gets accuracy {base_test['Rule: current rate vs required rate']['Accuracy']:.3f} / AUC {base_test['Rule: current rate vs required rate']['ROC_AUC']:.3f}, majority class {base_test['Majority class']['Accuracy']:.3f}. "
    f"Validation AUC was {R['cls_gap']['val_auc']:.3f} and test AUC is {R['cls_gap']['test_auc']:.3f}: no sign of over-fitting to the validation set. Accuracy by stage: {bt.acc.iloc[0]:.2f} at the start, {bt.acc.iloc[-1]:.2f} in the last overs.")
""")

md(r"""
# 25. Regression Task: Projected First-Innings Score
Second supervised task on the same data. Target `final_score`; features: the first-innings state (`InningsFeatureBuilder`: score, wickets, balls, run rates, momentum, teams, ground, stage, run-rate projections). Split: **same chronological match split** (the first-innings states of the same train / validation / test matches).
Metrics: **MSE, MAE, RMSE, RÂ²**. Baseline: the current-run-rate projection (score + run rate x balls left).
""")
code(r"""
inn1 = inn1.copy(); inn1["split"] = np.where(inn1.date >= te.date.min(), "test", np.where(inn1.date >= va.date.min(), "val", "train"))
RAW_R = ["batting_team", "bowling_team", "venue", "score", "wickets_down", "balls_bowled", "runs_last_5"]
rtr, rva, rte = (inn1[inn1.split == s].reset_index(drop=True) for s in ("train", "val", "test")); rtv = pd.concat([rtr, rva]).reset_index(drop=True)
print("first-innings rows train / val / test:", len(rtr), len(rva), len(rte), "| matches:", rtr.match_id.nunique(), rva.match_id.nunique(), rte.match_id.nunique())
RN = InningsFeatureBuilder.NUM
def build_reg(model, scale=True):
    return Pipeline([("builder", InningsFeatureBuilder()), ("prep", make_prep(RN, SEL_CAT, scale=scale)), ("model", model)])
def reg_metrics(y, p):
    mse = mean_squared_error(y, p); return dict(MSE=mse, MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mse)), R2=r2_score(y, p))
Fr = InningsFeatureBuilder().fit(rtr[RAW_R]).transform(rva[RAW_R])
RBASE = {"Constant (mean total)": np.full(len(rva), rtr.final_score.mean()), "Current-run-rate projection": Fr.projected_crr.values, "Run rate of last 5 overs projection": Fr.projected_last5.values}
RB = pd.DataFrame({k: reg_metrics(rva.final_score, v) for k, v in RBASE.items()}).T; display(RB.round(2))
THINR = (rtr.balls_bowled % 3 == 0).values
def rmk(n):
    return {"Linear Regression": (LinearRegression(), "linear", True), "Ridge": (Ridge(alpha=10), "linear", True), "Decision Tree": (DecisionTreeRegressor(min_samples_leaf=30, max_depth=12, random_state=RANDOM_STATE), "tree", False),
            "Random Forest": (RandomForestRegressor(n_estimators=150, min_samples_leaf=30, max_features=0.5, n_jobs=-1, random_state=RANDOM_STATE), "bagging", False),
            "Extra Trees": (ExtraTreesRegressor(n_estimators=150, min_samples_leaf=30, max_features=0.7, n_jobs=-1, random_state=RANDOM_STATE), "bagging", False),
            "Gradient Boosting": (GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.08, subsample=0.8, min_samples_leaf=50, random_state=RANDOM_STATE), "boosting", False),
            "XGBoost": (XGBRegressor(n_estimators=400, learning_rate=0.04, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, tree_method="hist", random_state=RANDOM_STATE, n_jobs=4), "boosting", False),
            "LightGBM": (LGBMRegressor(n_estimators=400, learning_rate=0.04, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1, n_jobs=4), "boosting", False)}[n]
RFIT, RVAL, RROWS = {}, {}, {}
for nm in ["Linear Regression", "Ridge", "Decision Tree", "Random Forest", "Extra Trees", "Gradient Boosting", "XGBoost", "LightGBM"]:
    m_, fam, sc = rmk(nm); t0 = time.time(); p_ = build_reg(m_, sc).fit(rtr[RAW_R], rtr.final_score); pv_ = np.maximum(p_.predict(rva[RAW_R]), rva.score.values)
    RFIT[nm], RVAL[nm] = p_, pv_; RROWS[nm] = dict(family=fam, fit_s=time.time() - t0, **reg_metrics(rva.final_score, pv_)); print(f"{nm:20s} val MAE {RROWS[nm]['MAE']:.2f} | RMSE {RROWS[nm]['RMSE']:.2f} | R2 {RROWS[nm]['R2']:.3f}")
""")
code(r"""
# tuning of the two strongest boosting models (RandomizedSearchCV, grouped by match, training matches only)
gkr = GroupKFold(3); RTUNE = {}
for nm, space, n_it in [("XGBoost", dict(model__n_estimators=[300, 500], model__learning_rate=[0.03, 0.06], model__max_depth=[3, 4, 6], model__min_child_weight=[10, 30, 60], model__subsample=[0.7, 0.9], model__reg_lambda=[1, 10, 30]), 8),
                        ("LightGBM", dict(model__n_estimators=[300, 500], model__learning_rate=[0.03, 0.06], model__num_leaves=[7, 15, 31], model__min_child_samples=[50, 100, 200], model__subsample=[0.7, 0.9], model__reg_lambda=[0, 10, 30]), 8)]:
    m_, fam, sc = rmk(nm); t0 = time.time()
    s = RandomizedSearchCV(build_reg(m_, sc), space, n_iter=n_it, cv=gkr, scoring="neg_mean_absolute_error", random_state=RANDOM_STATE, n_jobs=1)
    s.fit(rtr[RAW_R][THINR], rtr.final_score[THINR], groups=rtr.match_id[THINR])
    best = {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in s.best_params_.items()}
    p_ = build_reg(clone(m_).set_params(**best), sc).fit(rtr[RAW_R], rtr.final_score); pv_ = np.maximum(p_.predict(rva[RAW_R]), rva.score.values)
    RFIT[nm + " (tuned)"], RVAL[nm + " (tuned)"] = p_, pv_; RROWS[nm + " (tuned)"] = dict(family=fam, fit_s=time.time() - t0, **reg_metrics(rva.final_score, pv_))
    RTUNE[nm] = dict(best_params=best, cv_MAE=float(-s.best_score_), val_MAE_default=RROWS[nm]["MAE"], val_MAE_tuned=RROWS[nm + " (tuned)"]["MAE"]); print(nm, "tuned:", best, "| val MAE", round(RROWS[nm + " (tuned)"]["MAE"], 2))
def rtuned(n): return clone(rmk(n)[0]).set_params(**RTUNE[n]["best_params"])
rmembers = [("ridge", build_reg(rmk("Ridge")[0], True)), ("rf", build_reg(rmk("Random Forest")[0], False)), ("xgb", build_reg(rtuned("XGBoost"), False)), ("lgbm", build_reg(rtuned("LightGBM"), False))]
for nm, mdl in [("Voting ensemble", VotingRegressor(rmembers, n_jobs=1)), ("Stacking ensemble", StackingRegressor(rmembers, final_estimator=RidgeCV(), cv=KFold(4, shuffle=False), n_jobs=1))]:
    t0 = time.time(); p_ = mdl.fit(rtr[RAW_R], rtr.final_score); pv_ = np.maximum(p_.predict(rva[RAW_R]), rva.score.values)
    RFIT[nm], RVAL[nm] = p_, pv_; RROWS[nm] = dict(family="ensemble", fit_s=time.time() - t0, **reg_metrics(rva.final_score, pv_))
RT = pd.DataFrame(RROWS).T;
for c in ["MSE", "MAE", "RMSE", "R2", "fit_s"]: RT[c] = RT[c].astype(float)
display(RT.sort_values("MAE").round(3))
""")
code(r"""
o = RT.MAE.sort_values(ascending=False).index; fig, ax = plt.subplots(1, 3, figsize=(17, 5.4))
fc = {"linear": C["blue"], "tree": C["gray"], "bagging": C["aqua"], "boosting": C["orange"], "ensemble": C["violet"]}
ax[0].barh(o, RT.loc[o, "MAE"], color=[fc[RT.loc[i, "family"]] for i in o]); ax[0].axvline(RB.loc["Current-run-rate projection", "MAE"], color="black", ls="--", lw=1); ax[0].set(title="Validation MAE in runs (dashed = run-rate projection)", xlabel="MAE")
ax[1].barh(o, RT.loc[o, "R2"], color=[fc[RT.loc[i, "family"]] for i in o]); ax[1].set(title="Validation RÂ²", xlabel="RÂ²", xlim=(RT.R2.min() - .03, RT.R2.max() + .02))
bestR = RT.MAE.idxmin(); st = rva.assign(err=np.abs(RVAL[bestR] - rva.final_score), over=rva.balls_bowled // 6 + 1, base=np.abs(Fr.projected_crr.values - rva.final_score)).groupby("over")[["err", "base"]].mean()
ax[2].plot(st.index, st.err, marker="o", color=C["orange"], label=bestR); ax[2].plot(st.index, st.base, marker="o", color=C["gray"], ls="--", label="run-rate projection"); ax[2].set(title="Mean absolute error by over", xlabel="over", ylabel="MAE (runs)"); ax[2].legend(fontsize=8)
finish("23_regression_comparison")
R["reg_val"] = {k: {kk: (v_ if kk == "family" else float(v_)) for kk, v_ in v.items()} for k, v in RROWS.items()}; R["reg_baselines_val"] = RB.round(4).to_dict("index"); R["reg_tuning"] = RTUNE; R["reg_by_over"] = st.round(3).to_dict("index")
say(f"**Interpretation.** The best validation model is **{bestR}** (MAE {RT.loc[bestR,'MAE']:.1f} runs, RÂ² {RT.loc[bestR,'R2']:.3f}) against {RB.loc['Current-run-rate projection','MAE']:.1f} runs for the current-run-rate projection. "
    "Early in the innings every method is poor (a total depends on what happens in the next 100 balls); the error falls steadily towards the end and learning beats the rule mostly in the **middle overs**, where wickets in hand and the phase matter.")
""")
code(r"""
RNAMES = {"linear_reg": ("Linear Regression", "linear", "Linear Regression"), "ridge": ("Ridge Regression", "linear", "Ridge"), "decision_tree_reg": ("Decision Tree", "tree", "Decision Tree"),
          "random_forest_reg": ("Random Forest", "bagging", "Random Forest"), "extra_trees_reg": ("Extra Trees", "bagging", "Extra Trees"), "gradient_boosting_reg": ("Gradient Boosting", "boosting", "Gradient Boosting"),
          "xgboost_reg": ("XGBoost (tuned)", "boosting", "XGBoost (tuned)"), "lightgbm_reg": ("LightGBM (tuned)", "boosting", "LightGBM (tuned)"), "voting_reg": ("Voting ensemble", "ensemble", "Voting ensemble"), "stacking_reg": ("Stacking ensemble", "ensemble", "Stacking ensemble")}
# final regression model: lowest validation MAE; ties within 0.15 runs -> the faster model
RTc = RT[RT.index.isin([v[2] for v in RNAMES.values()])]  # only models that are exported to the API are candidates
near_r = RTc[RTc.MAE <= RTc.MAE.min() + 0.15].sort_values("fit_s"); FINAL_REG_KEY = near_r.index[0]
FINAL_REG_ID = next(k for k, v in RNAMES.items() if v[2] == FINAL_REG_KEY)
# prediction interval: validation residual quantiles per phase (from models fitted on the training matches)
def phase_q(key):
    res = rva.final_score.values - RVAL[key]; ph = phase_of(rva.balls_bowled.values); out = {}
    for p in ("powerplay", "middle", "death"): out[p] = [float(np.quantile(res[ph == p], .10)), float(np.quantile(res[ph == p], .90))]
    return out
REG_FINAL, REG_TEST, REG_IV = {}, {}, {}
for mid, (nm, fam, key) in RNAMES.items():
    p_ = clone(RFIT[key]).fit(rtv[RAW_R], rtv.final_score); REG_FINAL[mid] = p_; pt_ = np.maximum(p_.predict(rte[RAW_R]), rte.score.values); REG_TEST[mid] = reg_metrics(rte.final_score, pt_); REG_IV[mid] = phase_q(key)
TR = pd.DataFrame(REG_TEST).T.rename(index={k: RNAMES[k][0] for k in REG_TEST}); display(TR.round(3))
Ftb = InningsFeatureBuilder().fit(rtv[RAW_R]).transform(rte[RAW_R]); rb_test = reg_metrics(rte.final_score, Ftb.projected_crr.values); print("run-rate projection baseline on test:", {k: round(v, 3) for k, v in rb_test.items()})
pr = np.maximum(REG_FINAL[FINAL_REG_ID].predict(rte[RAW_R]), rte.score.values); lo_, hi_ = pr + np.array([REG_IV[FINAL_REG_ID][p][0] for p in phase_of(rte.balls_bowled.values)]), pr + np.array([REG_IV[FINAL_REG_ID][p][1] for p in phase_of(rte.balls_bowled.values)])
cover = float(((rte.final_score.values >= lo_) & (rte.final_score.values <= hi_)).mean())
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8)); smp = np.random.RandomState(3).choice(len(rte), 3000, replace=False)
ax[0].scatter(rte.final_score.values[smp], pr[smp], s=5, alpha=.25, color=C["blue"]); ax[0].plot([80, 260], [80, 260], "--", color="black"); ax[0].set(title="Predicted vs actual final score (test)", xlabel="actual", ylabel="predicted")
ax[1].hist(rte.final_score.values - pr, bins=50, color=C["aqua"], edgecolor="white"); ax[1].set(title="Residuals (actual minus predicted, test)", xlabel="runs")
mt = rte.match_id.iloc[0]; d_ = rte[rte.match_id == mt]; ax[2].plot(d_.balls_bowled / 6, pr[(rte.match_id == mt).values], color=C["orange"], label="prediction"); ax[2].fill_between(d_.balls_bowled / 6, lo_[(rte.match_id == mt).values], hi_[(rte.match_id == mt).values], color=C["orange"], alpha=.2, label="80 % range")
ax[2].axhline(d_.final_score.iloc[0], color="black", ls="--", label="actual total"); ax[2].set(title="One test innings: projection and range", xlabel="over", ylabel="projected total"); ax[2].legend(fontsize=8)
finish("24_regression_test", f"Final regression model on test: {RNAMES[FINAL_REG_ID][0]}")
R["reg_test"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in REG_TEST.items()}; R["reg_test_baseline"] = {k: float(v) for k, v in rb_test.items()}; R["final_reg"] = dict(id=FINAL_REG_ID, name=RNAMES[FINAL_REG_ID][0], interval_coverage_test=cover, interval=REG_IV[FINAL_REG_ID])
rm_ = REG_TEST[FINAL_REG_ID]
say(f"**Result.** Final regression model **{RNAMES[FINAL_REG_ID][0]}** on unseen test matches: **MSE {rm_['MSE']:.0f}, MAE {rm_['MAE']:.2f}, RMSE {rm_['RMSE']:.2f}, RÂ² {rm_['R2']:.3f}** (run-rate projection: MAE {rb_test['MAE']:.2f}, RMSE {rb_test['RMSE']:.2f}, RÂ² {rb_test['R2']:.3f}). "
    f"The per-phase 80 % range from validation residuals covers {cover*100:.1f} % of test totals (target 80 %).")
""")
