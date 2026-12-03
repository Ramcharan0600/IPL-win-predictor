# IPL Live Win Predictor

End-to-end supervised machine-learning project on ball-by-ball IPL data:

| Task | Type | Target | Metrics |
|---|---|---|---|
| Will the chasing team win from this match state? | **Classification** | `chase_win` (1/0), output = probability | Accuracy, Precision, Recall, F1, ROC-AUC (+ Brier, calibration) |
| What will the first innings total be? | **Regression** | `final_score` (runs), output = score + 80 % range | MSE, MAE, RMSE, R² |

```
Dataset (Cricsheet) -> Jupyter notebook -> sklearn Pipeline (features + preprocessing + model)
   -> models/*.joblib -> FastAPI backend -> React web app -> live prediction
```

The notebook is the training layer (80 % of matches for training/validation, newest 20 % as untouched test set). The
**complete fitted pipeline** (feature builder, encoder, scaler, model) is saved with `joblib`; the API only loads it.

## What is in the web app

| Tab | Purpose |
|---|---|
| **Live match** | Score a chase ball by ball (or Auto-play): win probability updates in real time through `POST /predict` |
| Win predictor | One-off prediction from any match state, compare every classifier on the same input |
| Score predictor | Projected first-innings total with an 80 % range |
| Replay a match | Probability curve of real held-out test matches, optionally overlaying two models |
| Models | Test-set metrics of all 21 selectable models, accuracy by stage, feature importance |
| **Project** | The whole notebook as a story: problem, dataset, data quality, EDA, features, split, models, CV, tuning, ensembles, diversity, explainability, error analysis, architecture (all plots + tables) |
| About | Data, split, limitations |

## Project structure

```
dataset/raw/           Cricsheet IPL zip (src/get_data.py downloads it)
notebooks/final_ml_project.ipynb   complete ML workflow (executed, outputs included)
models/                model_pipeline.joblib (default classifier), classification/*.joblib, regression/*.joblib,
                       registry.json, model_metadata.json
backend/               FastAPI app (app.py, routes/, schemas.py, model_store.py, cricket_features.py)
frontend/              React 18 + Vite app
reports/               figures/ (all plots), results.json (every number the notebook measured), project_report.docx
src/                   scripts that build / execute the notebook and the report
architecture.png, Dockerfile, render.yaml, requirements.txt
```

## Run locally

Requires Python 3.12 and Node 20+.

```bash
pip install -r requirements.txt

# 1. (optional) retrain: rebuilds and executes the notebook, re-exports every model and figure
python src/get_data.py
python src/build_notebook.py run

# 2. backend (loads the saved pipelines)
cd backend
python -m uvicorn app:app --port 8000          # API docs: http://localhost:8000/docs

# 3. frontend (new terminal)
cd frontend
npm install
npm run dev                                    # http://localhost:5180  (proxies the API on :8000)
```

Single-service mode: `cd frontend && npm run build`, then start the backend; it serves the built app and API on one port.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | – | status, model loaded, number of models, version |
| GET | `/models` | – | every selectable model with test metrics |
| POST | `/predict` | `batting_team, bowling_team, venue, score, wickets_down, overs, target, [runs_last_5], [model_id]` | `win_probability`, `predicted_class`, `confidence`, situation, warnings |
| POST | `/predict-score` | same without `target` | `projected_score`, 80 % `interval`, run-rate projection |
| POST | `/win-curve` | `match_id, [model_id]` | probability after every over of a held-out match |
| GET | `/project`, `/model-info`, `/options`, `/samples` | – | data used by the web app |

```bash
curl -s localhost:8000/predict -H "Content-Type: application/json" -d '{
  "batting_team":"Chennai Super Kings","bowling_team":"Mumbai Indians","venue":"Wankhede Stadium, Mumbai",
  "score":120,"wickets_down":4,"overs":16.0,"target":178}'
```

Invalid input (e.g. `overs: 25`, equal teams, score above target) returns HTTP 422 with `{"error": {"code": "invalid_input", ...}}`;
an unknown `model_id` returns 404.

## Deployment

`render.yaml` defines one Render web service (pip + npm build, `uvicorn`, health check `/health`); the `Dockerfile` builds the same
single-service image for any container host. Both need the `models/` and `reports/figures/` folders in the repository.
Set `ALLOWED_ORIGINS` if the frontend is hosted on a different domain, and `VITE_API_URL` at build time for a separate frontend.

## Reproducibility

Fixed `random_state=42`; paths are relative to the project root; versions are pinned in `requirements.txt`; splits are by match and
in time; preprocessing is fitted on training data only. Dataset licence: Cricsheet data is open (see cricsheet.org).

## Limitations

No player, pitch, weather or toss information; 20-over uninterrupted matches only; scoring rates drift, so models should be retrained
each season. Probabilities are estimates for education and analysis, not betting advice.
