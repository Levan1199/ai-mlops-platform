from fastapi import FastAPI, HTTPException

from .schemas import(
    PredictRequest,
    PredictResponse,
    TrainRequest,
    TrainResponse,)


from .service import RFService


app = FastAPI(title="RF Platform API")
rf_service = RFService()

@app.get("/health")
def heath():
    return {"status" : "ok"}

@app.post("/models/train", response_model=TrainResponse)
def train_model(request: TrainRequest):
    accuracy, trained_samples = rf_service.train(
        n_trees=request.n_trees,
        max_depth=request.max_depth,
        n_features=request.n_features,    
        )

    return TrainResponse(
        accuracy=accuracy,
        trained_samples=trained_samples,
    )

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        return rf_service.predict(request.features)
    except FileNotFoundError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

