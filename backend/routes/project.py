import json

from fastapi import APIRouter, HTTPException

import model_store

router = APIRouter(tags=["information"])
RESULTS = model_store.ROOT / "reports" / "results.json"


@router.get("/project")
def project():
    """Everything the notebook measured (data quality, EDA, feature selection, CV, tuning, ensembles, errors ...).
    Written by the notebook to reports/results.json; the web app's Project page renders it."""
    if not RESULTS.exists():
        raise HTTPException(404, "reports/results.json not found. Run the notebook first.")
    return json.loads(RESULTS.read_text(encoding="utf-8"))


DOC = model_store.ROOT / "docs" / "WALKTHROUGH.md"


@router.get("/documentation")
def documentation():
    """The project walkthrough (Markdown) shown on the web app's Documentation page."""
    if not DOC.exists():
        raise HTTPException(404, "docs/WALKTHROUGH.md not found.")
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(DOC.read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8")
