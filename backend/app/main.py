from os import error
import secrets
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from .database import init_db
from time import perf_counter
from .database import log_prediction, get_drift_samples
from .drift import calculate_psi, calculate_ks
from .schemas import(
    PredictRequest,
    PredictResponse,
    TrainRequest,
    TrainResponse,
    PromoteResponse,
    ModelVersionResponse,
    RiskCardResponse,
    RiskCardUpdate,)

from fastapi.middleware.cors import CORSMiddleware
from .service import RFService, MODEL_NAME
from .search import rebuild_index, search
from mlflow.exceptions import MlflowException
from .database import init_db, log_prediction, get_drift_samples, get_latency_samples, get_risk_card, update_risk_card
from fastapi import Depends, Header, HTTPException
import os 

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title="RF Platform API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rf_service = RFService()

def require_admin_key(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    expected_key = os.getenv("PLATFORM_ADMIN_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="Admin API key is not configured.",
        )

    if x_api_key is None or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing admin API key.",
        )
    

@app.get("/health")
def heath():
    return {"status" : "ok"}

@app.post("/models/train", response_model=TrainResponse, dependencies=[Depends(require_admin_key)])
def train_model(request: TrainRequest):
    accuracy, trained_samples, run_id, model_version = rf_service.train(
        n_trees=request.n_trees,
        max_depth=request.max_depth,
        n_features=request.n_features,    
    )

    return TrainResponse(
        accuracy=accuracy,
        trained_samples=trained_samples,
        run_id=run_id,
        model_version=model_version,
    )

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    start_at = perf_counter()

    try:
        result = rf_service.predict(request.features)
    except FileNotFoundError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except MlflowException as error:
        raise HTTPException(status_code=409, detail=f"Production model is unavailable: {error}",) from error

    latency_ms = (perf_counter() - start_at) * 1000

    log_prediction(request.features, result, latency_ms)
    result["latency_ms"] = round(latency_ms, 2)
    return result

@app.post("/models/{version}/promote", response_model=PromoteResponse, dependencies=[Depends(require_admin_key)])
def promote_model(version: str):
    try:
        promoted_version=rf_service.promote_model(version)
    except MlflowException as error:
        raise HTTPException(status_code=404,
                            detail=f"Could not find or promote model version {version}: {error}",) from error
    return PromoteResponse(alias="production", version=promoted_version)

@app.get("/models", response_model=list[ModelVersionResponse])
def list_models():
    try:
        return rf_service.list_models()
    except MlflowException as error:
        raise HTTPException(status_code=503,
                            detail=f"Could not retrieve models from MLflow: {error}",) from error

@app.get("/models/{version}/risk-card", response_model=RiskCardResponse)
def read_risk_card(version: str):
    card = get_risk_card(MODEL_NAME, version)
    if card is None:
        raise HTTPException(status_code=404,
                            detail=f"No risk card found for model version {version}.")
    return card

@app.put("/models/{version}/risk-card", response_model=RiskCardResponse, dependencies=[Depends(require_admin_key)])
def edit_risk_card(version: str, request: RiskCardUpdate):
    updated = update_risk_card(MODEL_NAME, version, request.intended_use, request.limitations)
    if not updated:
        raise HTTPException(status_code=404,
                            detail=f"No risk card found for model version {version}.")
    return get_risk_card(MODEL_NAME, version)

@app.post("/search/reindex", dependencies=[Depends(require_admin_key)])
def reindex_documents():
    return {"documents": rebuild_index()}

@app.get("/search")
def search_docs(q: str):
    return search(q)

@app.get("/monitoring/drift")
def get_model_drift(
    model_name: str,
    model_version: str,
    limit: int = 100,
):
    baseline, recent = get_drift_samples(model_name, model_version, limit)
    if baseline is None:
        raise HTTPException(
            status_code=404,
            detail=f"No feature baseline found for that model version.",
        )

    if not recent:
        raise HTTPException(
            status_code=404,
            detail=f"No prediction inputs found for that model version yet.",
        )

    feature_results = []

    for index in range(len(baseline[0])):
        reference_values = [row[index] for row in baseline]
        current_values = [row[index] for row in recent]

        psi = calculate_psi(reference_values, current_values)
        ks_statistic, ks_pvalue = calculate_ks(reference_values, current_values)

        feature_results.append({
            "feature_index": index,
            "psi": psi,
            "ks_statistic": ks_statistic,
            "ks_p_value": ks_pvalue,
        })

    return {
        "model_name": model_name,
        "model_version": model_version,
        "prediction_samples": len(recent),
        "features": feature_results,
    }

@app.get("/monitoring/latency")
def get_model_latency(
    model_name: str,
    model_version: str,
    limit: int = 20,
):
    samples = get_latency_samples(model_name, model_version, limit)

    return {
        "model_name": model_name,
        "model_version": model_version,
        "samples": samples,
    }