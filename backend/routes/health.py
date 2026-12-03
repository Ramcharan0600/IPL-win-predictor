from fastapi import APIRouter

import model_store

router = APIRouter()


@router.get("/health", tags=["system"])
def health():
    """Liveness + model status."""
    try:
        reg = model_store.get_registry()
        model_store.get_pipeline(None, "classification")
        model_store.get_pipeline(None, "regression")
        return {"status": "ok", "model_loaded": True, "default_classification": reg["default_classification"],
                "default_regression": reg["default_regression"], "models_available": len(reg["models"]), "version": reg["version"]}
    except Exception as exc:  # pragma: no cover
        return {"status": "error", "model_loaded": False, "detail": str(exc)}
