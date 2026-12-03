import json

import numpy as np
import pandas as pd
from fastapi import APIRouter

import model_store
from schemas import CurveRequest, ScoreRequest, WinRequest

router = APIRouter(tags=["prediction"])


class NoSuchMatch(Exception):
    pass


def _row(req, target=None):
    d = dict(batting_team=req.batting_team, bowling_team=req.bowling_team, venue=req.venue, score=req.score,
             wickets_down=req.wickets_down, balls_bowled=req.balls, runs_last_5=req.runs_last_5)
    if target is not None:
        d["target"] = target
    return pd.DataFrame([d])


@router.post("/predict")
def predict_win(req: WinRequest):
    """Win probability of the CHASING team (second innings) with the chosen classification model."""
    entry = model_store.get_entry(req.model_id, "classification")
    p = float(model_store.predict_win(_row(req, req.target), entry["id"])[0])
    left_b, left_r = 120 - req.balls, req.target - req.score
    warns = model_store.check_known(req.batting_team, req.bowling_team, req.venue)
    if left_r > 6 * left_b:
        warns.append("More than 6 runs per ball are needed: the chase is practically impossible.")
    if req.runs_last_5 is None:
        imputed = ["runs_last_5"]
    else:
        imputed = []
    fav = req.batting_team if p >= 0.5 else req.bowling_team
    return {
        "task": "classification", "win_probability": round(p, 4), "lose_probability": round(1 - p, 4),
        "predicted_class": "chasing team wins" if p >= 0.5 else "chasing team loses",
        "favourite": fav, "confidence": model_store.confidence_label(p),
        "situation": {"runs_left": left_r, "balls_left": left_b, "wickets_left": 10 - req.wickets_down,
                      "current_run_rate": round(req.score * 6 / max(req.balls, 1), 2), "required_run_rate": round(left_r * 6 / left_b, 2)},
        "imputed_fields": imputed, "warnings": warns, "model": model_store.model_summary(entry),
    }


@router.post("/predict-score")
def predict_score(req: ScoreRequest):
    """Projected final score of the first innings with the chosen regression model, with an 80 % range."""
    entry = model_store.get_entry(req.model_id, "regression")
    df = _row(req)
    pred = model_store.predict_score(df, entry["id"])
    lo, hi = model_store.score_interval(pred, df["balls_bowled"].to_numpy(), entry)
    crr = req.score * 6 / req.balls
    left = 120 - req.balls
    base = req.score + crr * left / 6
    warns = model_store.check_known(req.batting_team, req.bowling_team, req.venue)
    return {
        "task": "regression", "projected_score": round(float(pred[0])), "interval": {"low": round(float(max(lo[0], req.score))), "high": round(float(hi[0])), "level": 0.8},
        "runs_to_come": round(float(pred[0]) - req.score), "run_rate_projection": round(base),
        "situation": {"balls_left": left, "wickets_left": 10 - req.wickets_down, "current_run_rate": round(crr, 2)},
        "imputed_fields": ["runs_last_5"] if req.runs_last_5 is None else [], "warnings": warns, "model": model_store.model_summary(entry),
    }


@router.post("/win-curve")
def win_curve(req: CurveRequest):
    """Replay a held-out test match: the win probability of the chasing team after every over."""
    path = model_store.ROOT / "backend" / "samples.json"
    match = next((m for m in json.loads(path.read_text(encoding="utf-8")) if m["match_id"] == req.match_id), None)
    if match is None:
        raise NoSuchMatch(f"No sample match '{req.match_id}'. See GET /samples.")
    entry = model_store.get_entry(req.model_id, "classification")
    df = pd.DataFrame(match["checkpoints"])
    probs = model_store.predict_win(df, entry["id"])
    points = [{"over": round(b / 6, 1), "score": int(s), "wickets": int(w), "win_probability": round(float(p), 4)}
              for b, s, w, p in zip(df["balls_bowled"], df["score"], df["wickets_down"], probs)]
    return {"match": {k: v for k, v in match.items() if k != "checkpoints"}, "points": points, "model": model_store.model_summary(entry)}
