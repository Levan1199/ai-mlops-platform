from pydantic import BaseModel, Field


class TrainRequest(BaseModel):
    n_trees: int = Field(default=5, ge=1)
    max_depth: int = Field(default=10, ge=1)
    n_features: int | None = Field(default=None, ge=1)


class TrainResponse(BaseModel):
    accuracy: float
    trained_samples: int
    run_id: str
    model_version: str


class PredictRequest(BaseModel):
    features: list[float] = Field(min_length=30, max_length=30)


class PredictResponse(BaseModel):
    prediction: int
    classes: list[int]
    probabilities: list[float]
    model_name: str 
    model_version: str
    tree_votes: list[int]
    feature_importances: list[float]

class PromoteResponse(BaseModel):
    alias: str
    version: str

class ModelVersionResponse(BaseModel):
    name: str
    version: str
    run_id: str
    accuracy: float | None = None
    alias: list[str] = Field(default_factory=list)
    