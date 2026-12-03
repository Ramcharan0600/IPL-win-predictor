"""Shared feature engineering for the IPL project.

Imported by BOTH the training notebook and the API; the fitted builders live INSIDE the saved pipelines
(`models/**/*.joblib`), so inference uses exactly the preprocessing that was used for training.

Raw input columns (one row = the match state after a legal delivery)
    batting_team, bowling_team, venue          text
    score, wickets_down, balls_bowled          numbers   (balls_bowled = legal deliveries so far, 0-120)
    target                                      number    (2nd innings only: first-innings total + 1)
    runs_last_5                                 number    (optional: runs in the last 30 balls; imputed when missing)
"""
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

BALLS = 120
WICKETS = 10

TEAM_ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Rising Pune Supergiant": "Rising Pune Supergiant",
}


def canon_team(name):
    name = str(name).strip()
    return TEAM_ALIASES.get(name, name)


def canon_venue(name):
    """Collapse spelling variants of the same ground ('M Chinnaswamy Stadium, Bengaluru' = 'M.Chinnaswamy Stadium')."""
    s = str(name).strip()
    s = s.split(",")[0]                                     # drop the ', City' suffix
    s = re.sub(r"[.\-']", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    s = s.replace("mahandra", "mahendra")
    return VENUE_ALIASES.get(s, s)


VENUE_ALIASES = {
    "feroz shah kotla": "arun jaitley stadium",
    "punjab cricket association stadium": "punjab cricket association is bindra stadium",
    "punjab cricket association is bindra stadium": "punjab cricket association is bindra stadium",
    "punjab cricket association is bindra stadium mohali": "punjab cricket association is bindra stadium",
    "sardar patel stadium": "narendra modi stadium",
    "motera stadium": "narendra modi stadium",
    "rajiv gandhi international stadium": "rajiv gandhi international stadium uppal",
    "rajiv gandhi international stadium uppal": "rajiv gandhi international stadium uppal",
    "dr y s rajasekhara reddy aca vdca cricket stadium": "aca vdca cricket stadium",
    "subrata roy sahara stadium": "maharashtra cricket association stadium",
    "brabourne stadium": "brabourne stadium",
    "m chinnaswamy stadium": "m chinnaswamy stadium",
    "ma chidambaram stadium chepauk": "ma chidambaram stadium",
}

CAT_COLS = ["batting_team", "bowling_team", "venue_group", "phase"]


def phase_of(balls_bowled):
    """powerplay = overs 1-6, middle = 7-15, death = 16-20"""
    b = np.asarray(balls_bowled)
    return np.where(b < 36, "powerplay", np.where(b < 90, "middle", "death"))


class _Base(BaseEstimator, TransformerMixin):
    """Common cleaning: canonical team / venue names, validated numbers, imputed last-5-overs runs, venue grouping."""

    def __init__(self, min_venue_rows=1500):
        self.min_venue_rows = min_venue_rows

    _RAW = ["batting_team", "bowling_team", "venue", "score", "wickets_down", "balls_bowled", "target", "runs_last_5"]

    def _prepare(self, X):
        X = pd.DataFrame(X).reindex(columns=self._RAW).copy()
        X["batting_team"] = X["batting_team"].map(canon_team)
        X["bowling_team"] = X["bowling_team"].map(canon_team)
        X["venue_c"] = X["venue"].map(canon_venue)
        for c in ["score", "wickets_down", "balls_bowled", "target", "runs_last_5"]:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        X["balls_bowled"] = X["balls_bowled"].clip(0, BALLS)
        X["wickets_down"] = X["wickets_down"].clip(0, WICKETS)
        X["score"] = X["score"].clip(lower=0)
        # momentum: runs in the last 30 balls. If it is not supplied, assume the innings run rate continued.
        est = np.where(X["balls_bowled"] <= 30, X["score"], X["score"] * 30.0 / X["balls_bowled"].clip(lower=1))
        X["runs_last5"] = X["runs_last_5"].fillna(pd.Series(est, index=X.index)).clip(lower=0)
        return X

    def fit(self, X, y=None):
        P = self._prepare(X)
        counts = P["venue_c"].value_counts()
        self.venues_ = sorted(counts[counts >= self.min_venue_rows].index)     # grounds with enough training data
        return self

    def _common(self, P):
        out = pd.DataFrame(index=P.index)
        out["batting_team"] = P["batting_team"]
        out["bowling_team"] = P["bowling_team"]
        out["venue_group"] = np.where(P["venue_c"].isin(self.venues_), P["venue_c"], "other ground")
        out["phase"] = phase_of(P["balls_bowled"].fillna(0))
        out["score"] = P["score"]
        out["wickets_down"] = P["wickets_down"]
        out["balls_bowled"] = P["balls_bowled"]
        out["balls_left"] = BALLS - P["balls_bowled"]
        out["wickets_left"] = WICKETS - P["wickets_down"]
        out["crr"] = P["score"] * 6.0 / P["balls_bowled"].clip(lower=1)
        out["runs_last5"] = P["runs_last5"]
        out["last5_rate"] = P["runs_last5"] * 6.0 / np.minimum(P["balls_bowled"].clip(lower=1), 30)
        out["form_vs_crr"] = out["last5_rate"] - out["crr"]
        out["resources_left"] = (out["balls_left"] / BALLS) * (out["wickets_left"] / WICKETS)
        return out


class ChaseFeatureBuilder(_Base):
    """2nd innings: adds the chase arithmetic (runs left, required rate, pressure)."""

    NUM = ["score", "wickets_down", "balls_bowled", "balls_left", "wickets_left", "crr", "runs_last5", "last5_rate", "form_vs_crr", "resources_left",
           "target", "runs_left", "rrr", "rrr_minus_crr", "runs_per_wicket_left", "par_ratio"]

    def transform(self, X):
        P = self._prepare(X)
        out = self._common(P)
        out["target"] = P["target"]
        out["runs_left"] = (P["target"] - P["score"]).clip(lower=0)
        out["rrr"] = np.where(out["balls_left"] > 0, out["runs_left"] * 6.0 / out["balls_left"].clip(lower=1), np.where(out["runs_left"] > 0, 36.0, 0.0))
        out["rrr"] = out["rrr"].clip(upper=36.0)                         # capped: 6 runs off every ball
        out["rrr_minus_crr"] = out["rrr"] - out["crr"]
        out["runs_per_wicket_left"] = out["runs_left"] / out["wickets_left"].clip(lower=1)
        out["par_ratio"] = P["score"] / (P["target"] * (P["balls_bowled"] / BALLS)).clip(lower=1)      # >1 = ahead of an even chase
        return out[CAT_COLS + self.NUM]


class InningsFeatureBuilder(_Base):
    """1st innings: adds the simple projection (current run rate carried forward) as a feature."""

    NUM = ["score", "wickets_down", "balls_bowled", "balls_left", "wickets_left", "crr", "runs_last5", "last5_rate", "form_vs_crr", "resources_left",
           "projected_crr", "projected_last5"]

    def transform(self, X):
        P = self._prepare(X)
        out = self._common(P)
        out["projected_crr"] = P["score"] + out["crr"] * out["balls_left"] / 6.0
        out["projected_last5"] = P["score"] + out["last5_rate"] * out["balls_left"] / 6.0
        return out[CAT_COLS + self.NUM]
