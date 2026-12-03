"""Request / response models with input validation (cricket rules)."""
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


def overs_to_balls(overs: float) -> int:
    """Cricket notation: 14.3 = 14 overs and 3 balls = 87 legal balls."""
    whole = int(overs + 1e-9)
    frac = round((overs - whole) * 10)
    if frac > 5:
        raise ValueError("The digit after the dot is balls and must be 0-5 (e.g. 14.3 means 14 overs and 3 balls).")
    return whole * 6 + frac


class _State(BaseModel):
    model_config = ConfigDict(extra="forbid")
    batting_team: str = Field(..., min_length=2, max_length=60, description="Team that is batting now")
    bowling_team: str = Field(..., min_length=2, max_length=60, description="Team that is bowling")
    venue: str = Field(..., min_length=2, max_length=120, description="Ground name")
    score: int = Field(..., ge=0, le=400, description="Runs scored so far in this innings")
    wickets_down: int = Field(..., ge=0, le=10, description="Wickets lost so far")
    overs: float = Field(..., ge=0, le=20, description="Overs bowled in cricket notation, e.g. 14.3 = 14 overs and 3 balls")
    runs_last_5: Optional[int] = Field(None, ge=0, le=150, description="Optional: runs scored in the last 5 overs (30 balls). Estimated when missing.")
    model_id: Optional[str] = Field(None, description="Which saved model to use (see GET /models). Default: the final model of the task.")

    @model_validator(mode="after")
    def _check(self):
        if self.batting_team.strip().lower() == self.bowling_team.strip().lower():
            raise ValueError("batting_team and bowling_team must be different teams.")
        overs_to_balls(self.overs)
        return self

    @property
    def balls(self) -> int:
        return overs_to_balls(self.overs)


class WinRequest(_State):
    """Second innings (the chase)."""
    target: int = Field(..., ge=1, le=450, description="Target to win = first-innings total + 1")

    @model_validator(mode="after")
    def _check_chase(self):
        if self.score >= self.target:
            raise ValueError("score must be below the target (the chase is already won otherwise).")
        if self.balls >= 120 or self.wickets_down >= 10:
            raise ValueError("The chase is over (20 overs bowled or all out); there is nothing left to predict.")
        return self


class ScoreRequest(_State):
    """First innings."""

    @model_validator(mode="after")
    def _check_innings(self):
        if self.balls < 1:
            raise ValueError("Enter at least one ball bowled (overs >= 0.1).")
        if self.balls >= 120 or self.wickets_down >= 10:
            raise ValueError("The innings is over; the final score is already known.")
        return self


class CurveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    match_id: str = Field(..., description="id of a held-out test match from GET /samples")
    model_id: Optional[str] = None
