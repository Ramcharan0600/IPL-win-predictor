from nbhelp import md, code

md(r"""
# 26. Final Model Selection Summary
| Task | Final model | Chosen by | Reported on |
|---|---|---|---|
| Classification (default in the app) | the model named in section 20b | lowest validation log-loss, simplest among near-ties | untouched test matches, once |
| Regression (default in the app) | the model named in section 25 | lowest validation MAE, fastest among near-ties | untouched test matches, once |

All other models stay **selectable in the web app**, so a user (or examiner) can compare them live on the same input.
""")
code(r"""
rows = []
for mid, (nm, fam, key) in EXPORT_CLS.items():
    rows.append(dict(task="classification", model=nm, family=fam, default="yes" if mid == FINAL_ID else "", **{k: CLS_TEST[mid][k] for k in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Brier"]}))
for mid, (nm, fam, key) in RNAMES.items():
    rows.append(dict(task="regression", model=nm, family=fam, default="yes" if mid == FINAL_REG_ID else "", **{k: REG_TEST[mid][k] for k in ["MSE", "MAE", "RMSE", "R2"]}))
SUMMARY = pd.DataFrame(rows); display(SUMMARY.round(3).fillna(""))
""")

md("# 27. Save the Models (joblib)")
md(r"""
Every selectable model is saved as **one `joblib` file that contains the complete pipeline** (feature builder, encoder / scaler, model), so the backend never re-implements preprocessing:
`models/classification/<id>.joblib`, `models/regression/<id>.joblib`, and **`models/model_pipeline.joblib`** = the default classification model. `models/registry.json` lists the models for the API / web app and `models/model_metadata.json` stores teams, grounds, features, split and test results.
""")
code(r"""
import datetime as dt
MODELS = ROOT / "models"; reg_models = []
def size_mb(p): return round(p.stat().st_size / 1e6, 2)
for mid, (nm, fam, key) in EXPORT_CLS.items():
    f = MODELS / "classification" / f"{mid}.joblib"; joblib.dump(CLS_FINAL[mid], f, compress=3)
    val = {k.replace("val_", ""): float(ALL.loc[key, k]) for k in ["val_Accuracy", "val_Precision", "val_Recall", "val_F1", "val_ROC_AUC", "val_Brier"]}
    reg_models.append(dict(id=mid, name=nm, task="classification", family=fam, file=f"models/classification/{mid}.joblib", size_mb=size_mb(f), is_default=bool(mid == FINAL_ID),
                           metrics=dict(test={k: float(v) for k, v in CLS_TEST[mid].items()}, validation=val)))
for mid, (nm, fam, key) in RNAMES.items():
    f = MODELS / "regression" / f"{mid}.joblib"; joblib.dump(REG_FINAL[mid], f, compress=3)
    reg_models.append(dict(id=mid, name=nm, task="regression", family=fam, file=f"models/regression/{mid}.joblib", size_mb=size_mb(f), is_default=bool(mid == FINAL_REG_ID),
                           metrics=dict(test={k: float(v) for k, v in REG_TEST[mid].items()}, validation={k: float(RROWS[key][k]) for k in ["MSE", "MAE", "RMSE", "R2"]}), interval=REG_IV[mid]))
joblib.dump(CLS_FINAL[FINAL_ID], MODELS / "model_pipeline.joblib", compress=3)
registry = dict(version="1.0.0", trained_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), default_classification=FINAL_ID, default_regression=FINAL_REG_ID, models=reg_models)
(MODELS / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

# teams and grounds offered in the app (the grounds the pipeline learned as separate categories)
bld = CLS_FINAL[FINAL_ID].named_steps["builder"]
last_year = pd.concat([tr, va, te]).assign(year=lambda d: d.date.dt.year).groupby("batting_team").year.max()
team_order = sorted(last_year.index, key=lambda t: (-last_year[t], t)); teams = [canon_team(t) for t in team_order]
allc = pd.concat([tr, va]); allc["vc"] = allc.venue.map(canon_venue)
labels = []
for v in bld.venues_:
    raw = allc.loc[allc.vc == v, "venue"].value_counts().index[0]; labels.append(dict(value=raw, label=raw, canonical=v))
meta = dict(
    project="IPL Live Win Predictor", version=registry["version"], trained_at=registry["trained_at"],
    dataset=R["dataset"], cleaning=R["cleaning"], states=R["states"], teams=teams, venues=list(bld.venues_), venue_labels=labels,
    split=R["split"], features=dict(classification=dict(numeric=SEL_NUM, categorical=SEL_CAT), regression=dict(numeric=RN, categorical=SEL_CAT)),
    final=dict(classification=dict(id=FINAL_ID, name=EXPORT_CLS[FINAL_ID][0], test=R["cls_test"][FINAL_ID], baselines=R["cls_test_baselines"], accuracy_by_stage=R["stage_test"]),
               regression=dict(id=FINAL_REG_ID, name=RNAMES[FINAL_REG_ID][0], test=R["reg_test"][FINAL_REG_ID], baseline=R["reg_test_baseline"], interval_coverage=R["final_reg"]["interval_coverage_test"])),
    top_features=R["permutation"], libraries=dict(python=platform.python_version(), sklearn=sklearn.__version__, xgboost=__import__("xgboost").__version__, lightgbm=__import__("lightgbm").__version__, pandas=pd.__version__, numpy=np.__version__),
    notes=["Probabilities are for the CHASING team in a standard 20-over innings.", "Trained on 2007/08 to 2026 IPL matches; scoring rates drift over time.", "Player quality, pitch, weather and toss are not modelled."])
(MODELS / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("saved", len(reg_models), "models;", sum(m["size_mb"] for m in reg_models), "MB in total | default classification:", FINAL_ID, "| default regression:", FINAL_REG_ID)
display(pd.DataFrame(reg_models)[["id", "task", "family", "size_mb", "is_default"]])
""")
code(r"""
# replayable held-out test matches for the web app (POST /win-curve): raw state after every over of the chase
smp = []
mt_all = te.groupby("match_id").agg(date=("date", "first"), bat=("batting_team", "first"), bowl=("bowling_team", "first"), venue=("venue", "first"), target=("target", "first"), win=("chase_win", "first"), n=("balls_bowled", "size"))
Tm = te.assign(p=CLS_FINAL[FINAL_ID].predict_proba(Xte)[:, 1]).groupby("match_id").p.agg(["min", "max"])
mt_all = mt_all.join(Tm); mt_all["swing"] = np.where(mt_all.win == 1, 1 - mt_all["min"], mt_all["max"])           # how far the eventual winner was written off
pick = list(mt_all[mt_all.win == 1].sort_values("swing", ascending=False).index[:4]) + list(mt_all[mt_all.win == 0].sort_values("swing", ascending=False).index[:3]) \
     + list(mt_all.assign(gap=(mt_all.swing - .5).abs()).sort_values("gap").index[:3])
pick = list(dict.fromkeys(pick))[:10]
fin = inn1.groupby("match_id").final_score.first()
for mid_ in sorted(pick, key=lambda m: mt_all.loc[m, "date"]):
    r_ = mt_all.loc[mid_]; d_ = te[(te.match_id == mid_) & (te.balls_bowled % 6 == 0)]
    cps = [dict(batting_team=x.batting_team, bowling_team=x.bowling_team, venue=x.venue, score=int(x.score), wickets_down=int(x.wickets_down), balls_bowled=int(x.balls_bowled), target=int(x.target), runs_last_5=int(x.runs_last_5)) for x in d_.itertuples()]
    smp.append(dict(match_id=str(mid_), date=str(r_.date.date()), batting_team=canon_team(r_.bat), bowling_team=canon_team(r_.bowl), venue=r_.venue, target=int(r_.target), chasing_team_won=bool(r_.win),
                    result=f"{canon_team(r_.bat)} {'won' if r_.win else 'lost'} the chase of {int(r_.target)}", label=f"{r_.date.date()}  {canon_team(r_.bat)} chasing {int(r_.target)} vs {canon_team(r_.bowl)}", checkpoints=cps))
(ROOT / "backend" / "samples.json").write_text(json.dumps(smp), encoding="utf-8")
print(len(smp), "sample matches saved;", sum(len(s["checkpoints"]) for s in smp), "checkpoints")
""")

md("# 28. Reload Verification")
code(r"""
loaded = joblib.load(MODELS / "model_pipeline.joblib")
ref = CLS_FINAL[FINAL_ID].predict_proba(Xte)[:, 1]; new = loaded.predict_proba(Xte)[:, 1]
ok_cls = bool(np.allclose(ref, new, atol=1e-9)); print("model_pipeline.joblib reload: identical probabilities on the test set ->", ok_cls, "| test AUC", round(roc_auc_score(yte, new), 4))
ok_all = {}
for m in registry["models"]:
    p_ = joblib.load(ROOT / m["file"])
    if m["task"] == "classification": ok_all[m["id"]] = bool(np.allclose(p_.predict_proba(Xte.head(500))[:, 1], CLS_FINAL[m["id"]].predict_proba(Xte.head(500))[:, 1], atol=1e-9))
    else: ok_all[m["id"]] = bool(np.allclose(p_.predict(rte[RAW_R].head(500)), REG_FINAL[m["id"]].predict(rte[RAW_R].head(500)), atol=1e-6))
print("all", len(ok_all), "saved pipelines reload and reproduce their predictions:", all(ok_all.values()))
# the pipeline works on raw input only (a single JSON-like state) and tolerates missing optional fields / unseen names
one = pd.DataFrame([dict(batting_team="Delhi Daredevils", bowling_team="Some New Team", venue="Unknown Ground", score=60, wickets_down=3, balls_bowled=48, target=170, runs_last_5=None)])
print("raw-state prediction with renamed / unseen names and missing optional field:", round(float(loaded.predict_proba(one)[0, 1]), 3))
R["reload"] = dict(default_identical=ok_cls, all_models_identical=all(ok_all.values()), n_models=len(ok_all))
""")

md("# 29. Architecture")
code(r"""
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(15, 6.2)); ax.axis("off"); ax.set_xlim(0, 15); ax.set_ylim(0, 6.2)
def box(x, y, w, h, t, c, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=c, ec="#333", lw=1.2)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color="#333"))
ax.text(3.3, 5.9, "OFFLINE: Jupyter notebook (training)", ha="center", fontweight="bold"); ax.text(11.2, 5.9, "ONLINE: serving", ha="center", fontweight="bold")
box(0.2, 4.4, 2.6, 1.1, "Cricsheet ball-by-ball\n(1,243 IPL matches)", "#dbe9fb"); box(3.3, 4.4, 2.6, 1.1, "Clean + match states\n(by-match 80/20 split)", "#dbe9fb")
box(0.2, 2.7, 2.6, 1.1, "Feature engineering\n(cricket_features.py)", "#fde5d6"); box(3.3, 2.7, 2.6, 1.1, "11 classifiers +\n10 regressors,\ntuning, CV, ensembles", "#fde5d6")
box(0.2, 1.0, 2.6, 1.1, "Evaluate: Accuracy, F1,\nROC-AUC / MSE, MAE,\nRMSE, R2 (test, once)", "#d9f3e9"); box(3.3, 1.0, 2.6, 1.1, "joblib pipelines +\nregistry.json +\nmodel_metadata.json", "#e7defa")
arr(1.5, 4.4, 1.5, 3.8); arr(2.8, 3.25, 3.3, 3.25); arr(4.6, 2.7, 4.6, 2.1); arr(3.3, 1.55, 2.8, 1.55); arr(2.8, 4.95, 3.3, 4.95); arr(4.6, 4.4, 4.6, 3.8)
box(7.0, 3.6, 2.6, 1.3, "FastAPI backend\n/health /models /predict\n/predict-score /win-curve", "#fde5d6"); box(10.2, 3.6, 2.2, 1.3, "React web app\n(model picker,\nforms, replay)", "#dbe9fb"); box(12.8, 3.6, 2.0, 1.3, "User", "#f5f5f5")
box(7.0, 1.2, 2.6, 1.3, "Loads saved pipelines\n(never retrains)", "#e7defa")
arr(5.9, 1.55, 7.0, 1.85, ); arr(8.3, 2.5, 8.3, 3.6); arr(9.6, 4.25, 10.2, 4.25); arr(10.2, 4.05, 9.6, 4.05); arr(12.4, 4.25, 12.8, 4.25)
ax.text(7.5, 0.4, "Same feature code is imported by the notebook and the API, and the fitted builder is inside every saved pipeline.", fontsize=9, style="italic")
plt.savefig(ROOT / "architecture.png", dpi=140, bbox_inches="tight"); plt.savefig(FIG / "25_architecture.png", dpi=130, bbox_inches="tight"); plt.show()
""")

md("# 30. Backend Integration Demo")
md("The FastAPI app (`backend/app.py`) loads the saved pipelines at start-up and serves them. The cell below calls the real application in-process with `TestClient`, exactly as the web app calls it over HTTP.")
code(r"""
from fastapi.testclient import TestClient
import importlib, app as api_app
importlib.reload(api_app); client = TestClient(api_app.app)
state = dict(batting_team="Chennai Super Kings", bowling_team="Mumbai Indians", venue="Wankhede Stadium, Mumbai", score=120, wickets_down=4, overs=16.0, target=178)
r_h = client.get("/health").json(); print("GET /health ->", r_h)
print("GET /models ->", [m["id"] for m in client.get("/models").json()["models"]][:6], "...")
demo = {}
for mid in ["logreg", "random_forest", FINAL_ID]:
    r = client.post("/predict", json={**state, "model_id": mid}); demo[mid] = r.json(); print(f"POST /predict [{mid}] ->", r.status_code, "P(win) =", r.json()["win_probability"], "|", r.json()["confidence"])
rs = client.post("/predict-score", json=dict(batting_team="Mumbai Indians", bowling_team="Chennai Super Kings", venue="Wankhede Stadium, Mumbai", score=88, wickets_down=2, overs=10.0)).json()
print("POST /predict-score ->", rs["projected_score"], "runs, 80% range", rs["interval"]["low"], "-", rs["interval"]["high"], "| run-rate projection", rs["run_rate_projection"])
cv = client.post("/win-curve", json=dict(match_id=smp[0]["match_id"])).json(); print("POST /win-curve ->", smp[0]["label"], "|", len(cv["points"]), "points, start", cv["points"][0]["win_probability"], "end", cv["points"][-1]["win_probability"])
bad = client.post("/predict", json={**state, "overs": 25}); print("invalid input ->", bad.status_code, bad.json()["error"]["code"])
bad2 = client.post("/predict", json={**state, "model_id": "nope"}); print("unknown model ->", bad2.status_code, bad2.json()["error"]["message"][:80])
R["api_demo"] = dict(health=r_h, predict=demo, score=rs, invalid_status=bad.status_code, unknown_model_status=bad2.status_code)
""")

md(r"""
# 31. Frontend, Deployment and Reproducibility
* **Frontend** (`frontend/`, React 18 + Vite): tabs *Win Predictor*, *Score Predictor*, *Replay a match*, *Models*, *About*. A **model picker** (loaded from `GET /models`) lets the user choose any of the 11 classifiers or 10 regressors and compare them on the same input; every call goes to the real API (no mock data); loading, validation and API errors are shown.
* **Run locally:** `pip install -r requirements.txt`; `uvicorn app:app --app-dir backend`; `cd frontend && npm install && npm run dev`. Production build: `npm run build`, after which the API serves the built app from one URL.
* **Deployment:** `render.yaml` describes one web service (build: pip + npm build, start: `uvicorn`), `Dockerfile` for container hosting. The web service needs the `models/` folder (about 30-60 MB of joblib files) in the repository.
* **Reproducibility:** fixed `random_state=42`, no absolute paths (paths relative to the project root), pinned requirements, the dataset is a public download (`src/get_data.py`), the notebook runs top to bottom; library versions are stored in `model_metadata.json`.
* **Monitoring ideas (MLOps):** log the inputs and predictions, track the share of high-confidence errors and the calibration on completed matches, and retrain each season because scoring rates drift (section 9.5).
""")

md("# 32. Findings, Limitations and Future Work")
code(r"""
fm, tm = CLS_TEST[FINAL_ID], REG_TEST[FINAL_REG_ID]; rb = base_test["Rule: current rate vs required rate"]
say(f'''
### Key findings
* **Classification (chase win):** the final {EXPORT_CLS[FINAL_ID][0]} reaches **{fm['Accuracy']*100:.1f} % accuracy, F1 {fm['F1']:.3f}, ROC-AUC {fm['ROC_AUC']:.3f}** on {len(test_ids)} unseen recent matches, versus {rb['Accuracy']*100:.1f} % / {rb['ROC_AUC']:.3f} for the hand-made required-rate rule and {base_test['Majority class']['Accuracy']*100:.1f} % for the majority class.
* **Accuracy is a function of the match stage:** about {bt.acc.iloc[0]*100:.0f} % at the start of a chase, {bt.acc.iloc[-1]*100:.0f} % in the last over. That is the correct behaviour: the model reports uncertainty when the match is open (calibration section 23).
* **Regression (first-innings total):** {RNAMES[FINAL_REG_ID][0]} has **MAE {tm['MAE']:.1f} runs, RMSE {tm['RMSE']:.1f}, R² {tm['R2']:.2f}** against MAE {rb_test['MAE']:.1f} for the run-rate projection; the 80 % range covers {cover*100:.0f} % of test totals.
* **Ensembles and tuning** give small gains (third decimal of AUC); the bigger improvements come from **feature engineering** (the chase arithmetic) and from **splitting by match** (a random row split inflates AUC from {R['leakage_demo']['match_split_auc']:.3f} to {R['leakage_demo']['random_row_split_auc']:.3f}).
* **Explainability:** runs left, required run rate and wickets in hand dominate, with the direction of every effect matching cricket logic.

### Limitations
* No player information (who is batting, who is bowling), pitch, weather, dew or toss; two chases with the same score but different batters look identical.
* Scoring rates drift over seasons; the test set is the newest data, so future performance may be lower until the model is retrained.
* Rain-affected, tied and no-result matches are excluded; shortened chases are not supported (the API assumes 20 overs).
* The 120 states of a match are strongly dependent, so effective sample size is the number of matches (~1,200), not the number of rows.
* Team names change (renamed franchises are merged); new teams or grounds are scored with less context (the API warns).

### Future work
Player-level strengths (batting and bowling ratings), pitch and weather features, live data feed, sequence models over the ball-by-ball history, per-season retraining with drift monitoring, and a post-match "key moments" explanation (largest probability swings).
''')
""")

md("# 33. Conclusion")
code(r"""
say(f'''
The project turns public ball-by-ball IPL data into a working product: **a live win probability** for the chasing team and **a projected score** for the batting team, delivered through a FastAPI backend and a React web app where the user **chooses the model**.
Following the CA4 workflow, the notebook defines the problem, inspects and cleans the data, engineers and selects features, splits **by match and in time (80 / 20)**, compares {len(EXPORT_CLS)} classifiers and {len(RNAMES)} regressors (linear, tree, bagging, boosting, voting, stacking), tunes with GridSearchCV / RandomizedSearchCV,
cross-validates by match, analyses diversity, explains the model (permutation, SHAP, partial dependence), studies errors and calibration, selects the final models on validation data only, evaluates them once on the test matches, saves complete pipelines with joblib, verifies reloading and integrates them with the API and UI.
Honest outcome: the model is clearly better than simple rules and well calibrated, but a T20 chase stays uncertain until late, and a state-only model cannot know about players, pitch or weather.
''')
import hashlib
R["figures"] = FIGURES; R["random_state"] = RANDOM_STATE
R["summary_table"] = json.loads(SUMMARY.to_json(orient="records"))
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "results.json").write_text(json.dumps(R, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)), encoding="utf-8")
print("results.json written with", len(R), "sections;", len(FIGURES), "figures")
""")
