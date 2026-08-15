from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)
from app.database import PredictionDatabase
from app.ml.runtime import ModelRuntime, ModelUnavailableError
from app.monitoring.metrics import INFERENCE_LATENCY, PREDICTIONS, REQUESTS
from app.version import __version__

router = APIRouter()


def get_runtime(request: Request) -> ModelRuntime:
    return request.app.state.runtime


def get_database(request: Request) -> PredictionDatabase:
    return request.app.state.database


RuntimeDependency = Annotated[ModelRuntime, Depends(get_runtime)]
DatabaseDependency = Annotated[PredictionDatabase, Depends(get_database)]


@router.get("/health", response_model=HealthResponse, tags=["operations"])
def health(request: Request) -> HealthResponse:
    return HealthResponse(
        status="healthy",
        version=__version__,
        environment=request.app.state.settings.environment,
    )


@router.get("/ready", tags=["operations"])
def ready(runtime: RuntimeDependency) -> Response:
    payload = runtime.status()
    if not payload["ready"]:
        return JSONResponse(payload, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)
    return JSONResponse(payload)


@router.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(
    payload: PredictionRequest,
    runtime: RuntimeDependency,
    database: DatabaseDependency,
) -> PredictionResponse:
    started = perf_counter()
    try:
        result = runtime.predict(payload.prompt, payload.response)
    except ModelUnavailableError as exc:
        REQUESTS.labels(endpoint="predict", status="unavailable").inc()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        REQUESTS.labels(endpoint="predict", status="error").inc()
        raise HTTPException(status_code=500, detail="Inference failed") from exc

    elapsed = perf_counter() - started
    REQUESTS.labels(endpoint="predict", status="success").inc()
    INFERENCE_LATENCY.labels(endpoint="predict").observe(elapsed)
    PREDICTIONS.labels(label=result.label).inc()
    database.log_prediction(payload.prompt, payload.response, result)
    return PredictionResponse(**result.__dict__)


@router.post("/batch-predict", response_model=BatchPredictionResponse, tags=["inference"])
def batch_predict(
    payload: BatchPredictionRequest,
    runtime: RuntimeDependency,
    database: DatabaseDependency,
) -> BatchPredictionResponse:
    started = perf_counter()
    try:
        pairs = [(item.prompt, item.response) for item in payload.items]
        results = runtime.predict_batch(pairs)
    except ModelUnavailableError as exc:
        REQUESTS.labels(endpoint="batch_predict", status="unavailable").inc()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        REQUESTS.labels(endpoint="batch_predict", status="error").inc()
        raise HTTPException(status_code=500, detail="Batch inference failed") from exc

    elapsed = perf_counter() - started
    REQUESTS.labels(endpoint="batch_predict", status="success").inc()
    INFERENCE_LATENCY.labels(endpoint="batch_predict").observe(elapsed)
    for item, result in zip(payload.items, results, strict=True):
        PREDICTIONS.labels(label=result.label).inc()
        database.log_prediction(item.prompt, item.response, result)
    return BatchPredictionResponse(
        results=[PredictionResponse(**result.__dict__) for result in results]
    )
