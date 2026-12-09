from os import error
from fastapi import FastAPI, HTTPException

from .schemas import(
    PredictRequest,
    PredictResponse,
    TrainRequest,
    TrainResponse,
    PromoteResponse,
    ModelVersionResponse,)

from fastapi.middleware.cors import CORSMiddleware
from .service import RFService
from mlflow.exceptions import MlflowException

app = FastAPI(title="RF Platform API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rf_service = RFService()

@app.get("/health")
def heath():
    return {"status" : "ok"}

@app.post("/models/train", response_model=TrainResponse)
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
    try:
        return rf_service.predict(request.features)
    except FileNotFoundError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except MlflowException as error:
        raise HTTPException(status_code=409, detail=f"Production model is unavailable: {error}",) from error

@app.post("/models/{version}/promote", response_model=PromoteResponse)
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