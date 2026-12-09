"""FastAPI service: ``POST /predict`` plus a web dashboard for the wine classifier.

Run:
    uvicorn api.main:app --reload            # http://127.0.0.1:8000
Interactive API docs at /docs (Swagger UI) and /redoc.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from wine_classifier import __version__
from wine_classifier.config import (
    FEATURE_LABELS,
    FEATURE_NAMES,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_PATH,
)
from wine_classifier.inference import (
    InputValidationError,
    load_model,
    load_model_card,
    predict_one,
)

from .schemas import (
    BatchRequest,
    BatchResponse,
    HealthResponse,
    PredictionResponse,
    WineFeatures,
)

STATIC_DIR = Path(__file__).parent / "static"
STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        STATE["model"] = load_model(MODEL_PATH)
        STATE["card"] = load_model_card()
    except FileNotFoundError:
        STATE["model"], STATE["card"] = None, {}
    yield
    STATE.clear()


app = FastAPI(
    title="Wine Cultivar Classifier",
    version=__version__,
    description=(
        "Predicts which of three cultivars a wine comes from, given 13 chemical "
        "measurements. The served object is the full scikit-learn pipeline "
        "(StandardScaler -> classifier) selected by stratified cross-validation."
    ),
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=1024)


def _model():
    if STATE.get("model") is None:
        raise HTTPException(503, "Model not loaded. Run `python train.py` first.")
    return STATE["model"]


def _predict(sample: WineFeatures) -> PredictionResponse:
    try:
        pred = predict_one(sample.ordered(), model=_model())
    except InputValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    return PredictionResponse(**pred.to_dict(), model_name=STATE["card"].get("model_name", ""))


# ---------------------------------------------------------------------------- API
@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["prediction"],
    summary="Predict the cultivar of one wine sample",
)
def predict(sample: WineFeatures) -> PredictionResponse:
    return _predict(sample)


@app.post(
    "/predict/batch",
    response_model=BatchResponse,
    tags=["prediction"],
    summary="Predict up to 1000 samples in one call",
)
def predict_batch(batch: BatchRequest) -> BatchResponse:
    return BatchResponse(predictions=[_predict(s) for s in batch.samples])


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    loaded = STATE.get("model") is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_name=STATE.get("card", {}).get("model_name"),
        version=__version__,
    )


@app.get("/model", tags=["meta"], summary="Model card: pipeline, protocol, metrics")
def model_info() -> dict:
    _model()
    return STATE["card"]


@app.get("/features", tags=["meta"], summary="Feature order, labels and training ranges")
def features() -> list[dict]:
    ranges = STATE.get("card", {}).get("training_feature_ranges", {})
    return [
        {"position": i + 1, "name": n, "label": FEATURE_LABELS[n], **ranges.get(n, {})}
        for i, n in enumerate(FEATURE_NAMES)
    ]


@app.get("/metrics", tags=["meta"], summary="All experiment results for the dashboard")
def metrics() -> dict:
    out = {}
    for name in (
        "experiment_summary",
        "test_metrics",
        "eda_summary",
        "scaling_experiment",
        "error_analysis",
    ):
        path = METRICS_DIR / f"{name}.json"
        if path.exists():
            out[name] = json.loads(path.read_text(encoding="utf-8"))
    if not out:
        raise HTTPException(404, "No metrics found. Run `python train.py` first.")
    out["eda_summary"].pop("describe", None)
    return out


@app.get("/examples", tags=["meta"], summary="Real held-out samples for each cultivar")
def examples() -> dict:
    path = Path(__file__).resolve().parents[1] / "examples" / "examples.json"
    if not path.exists():
        raise HTTPException(404, "No examples. Run `python train.py` first.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.exception_handler(InputValidationError)
async def _invalid_input(_: Request, exc: InputValidationError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# --------------------------------------------------------------------------- web UI
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=FIGURES_DIR), name="figures")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
