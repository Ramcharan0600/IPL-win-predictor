from fastapi import APIRouter

import model_store

router = APIRouter(tags=["models"])


@router.get("/models")
def list_models():
    """Every selectable model with its task, test-set metrics and size. Use `id` as `model_id` in the prediction endpoints."""
    reg = model_store.get_registry()
    return {
        "default_classification": reg["default_classification"],
        "default_regression": reg["default_regression"],
        "models": [{k: m[k] for k in ("id", "name", "task", "family", "size_mb", "is_default", "metrics")} for m in reg["models"]],
    }
