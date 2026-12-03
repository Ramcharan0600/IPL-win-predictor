"""FastAPI backend: loads the saved model pipelines once and serves predictions.

Run:  cd backend && python -m uvicorn app:app --port 8000
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import model_store
from routes import health, info, models, predict, project


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_store.get_registry()
    model_store.get_meta()
    model_store.get_pipeline(None, "classification")    # load the default models once at start-up; requests never retrain
    model_store.get_pipeline(None, "regression")
    yield


app = FastAPI(title="IPL Live Win Predictor API", version="1.0.0", lifespan=lifespan,
              description="Win probability of the chasing team and projected first-innings score from the live match state, using saved scikit-learn pipelines.")

origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": str(e["msg"]).replace("Value error, ", "")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": {"code": "invalid_input", "message": "The request contains invalid values.", "details": details}})


@app.exception_handler(model_store.UnknownModel)
async def unknown_model_handler(request: Request, exc: model_store.UnknownModel):
    return JSONResponse(status_code=404, content={"error": {"code": "unknown_model", "message": str(exc), "details": []}})


@app.exception_handler(predict.NoSuchMatch)
async def no_match_handler(request: Request, exc: predict.NoSuchMatch):
    return JSONResponse(status_code=404, content={"error": {"code": "unknown_match", "message": str(exc), "details": []}})


@app.exception_handler(Exception)
async def unexpected_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": {"code": "internal_error", "message": "Prediction failed.", "details": [str(exc)]}})


app.include_router(health.router)
app.include_router(predict.router)
app.include_router(info.router)
app.include_router(models.router)
app.include_router(project.router)

# plots produced by the notebook (shown on the web app's Project page)
_figs = Path(__file__).resolve().parent.parent / "reports" / "figures"
if _figs.exists():
    app.mount("/figures", StaticFiles(directory=_figs), name="figures")

# Optional single-service deployment: serve the built React app from the same server
_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="web")


if __name__ == "__main__":      # allows:  python backend/app.py
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
