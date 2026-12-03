import json

from fastapi import APIRouter, HTTPException

import model_store

router = APIRouter(tags=["information"])


@router.get("/model-info")
def model_info():
    """Model, data and test-set results (used by the dashboard)."""
    return model_store.get_meta()


@router.get("/options")
def options():
    """Teams and grounds known to the models (used to fill the drop-downs)."""
    m = model_store.get_meta()
    return {"teams": m["teams"], "venues": m["venue_labels"]}


@router.get("/samples")
def samples():
    """Held-out test matches (never used for training) that can be replayed with POST /win-curve."""
    p = model_store.ROOT / "backend" / "samples.json"
    if not p.exists():
        raise HTTPException(404, "samples.json not found")
    data = json.loads(p.read_text(encoding="utf-8"))
    return [{k: v for k, v in s.items() if k != "checkpoints"} for s in data]
