"""Loads the saved pipelines (never retrains) and exposes prediction helpers.

models/registry.json lists every selectable model (classification: will the chasing team win?;
regression: projected first-innings score). Pipelines are loaded lazily and the most recent few stay in memory.
The default classification model is models/model_pipeline.joblib.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import cricket_features  # noqa: F401  (needed so joblib can unpickle the feature builders)
from cricket_features import canon_team, phase_of

ROOT = Path(__file__).resolve().parent.parent
META_PATH = Path(os.environ.get("META_PATH", ROOT / "models" / "model_metadata.json"))
REGISTRY_PATH = Path(os.environ.get("REGISTRY_PATH", ROOT / "models" / "registry.json"))


class UnknownModel(Exception):
    pass


@lru_cache(maxsize=1)
def get_meta() -> dict:
    return json.loads(META_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_registry() -> dict:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def get_entry(model_id: str | None, task: str) -> dict:
    reg = get_registry()
    model_id = model_id or reg["default_" + task]
    for m in reg["models"]:
        if m["id"] == model_id:
            if m["task"] != task:
                raise UnknownModel(f"Model '{model_id}' is a {m['task']} model; this endpoint needs a {task} model.")
            return m
    ids = ", ".join(m["id"] for m in reg["models"] if m["task"] == task)
    raise UnknownModel(f"Unknown model_id '{model_id}'. Available {task} models: {ids}")


@lru_cache(maxsize=6)
def _load(path: str):
    return joblib.load(path)


def get_pipeline(model_id: str | None = None, task: str = "classification"):
    return _load(str(ROOT / get_entry(model_id, task)["file"]))


def model_summary(entry: dict) -> dict:
    return {"id": entry["id"], "name": entry["name"], "task": entry["task"], "family": entry["family"], "version": get_registry()["version"]}


def predict_win(df: pd.DataFrame, model_id: str | None = None) -> np.ndarray:
    """P(chasing team wins) for each row of raw match-state columns."""
    return get_pipeline(model_id, "classification").predict_proba(df)[:, 1]


def predict_score(df: pd.DataFrame, model_id: str | None = None) -> np.ndarray:
    """Projected final first-innings score (never below the current score)."""
    p = get_pipeline(model_id, "regression").predict(df)
    return np.maximum(p, df["score"].to_numpy(float))


def score_interval(pred: np.ndarray, balls_bowled: np.ndarray, entry: dict):
    """80 % range from validation residuals, calibrated separately for powerplay / middle / death overs."""
    iv = entry["interval"]
    ph = phase_of(balls_bowled)
    lo = np.array([iv[p][0] for p in ph]); hi = np.array([iv[p][1] for p in ph])
    return pred + lo, pred + hi


def confidence_label(p_win: float) -> str:
    gap = abs(p_win - 0.5)
    return "very close" if gap < 0.10 else "leaning" if gap < 0.25 else "strong favourite" if gap < 0.40 else "near certain"


def check_known(batting: str, bowling: str, venue: str) -> list[str]:
    """Warnings for names the model has not seen (they are still scored, but with less reliable context)."""
    meta = get_meta()
    warns = []
    for role, t in (("batting", batting), ("bowling", bowling)):
        if canon_team(t) not in meta["teams"]:
            warns.append(f"The {role} team '{t}' is not in the training data; its strength is not known to the model.")
    from cricket_features import canon_venue
    if canon_venue(venue) not in meta["venues"]:
        warns.append(f"The ground '{venue}' has little or no training data; it is treated as 'other ground'.")
    return warns
