from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from .database import save_feature_baseline, save_risk_card
from rf_platform.client import RFClient

import os
import mlflow
from mlflow import MlflowClient, MlflowException


MODEL_NAME = "breast-cancer-rf"

DEFAULT_INTENDED_USE = (
    "Demo classifier that predicts whether a breast tumour is malignant or benign. "
    "Not for clinical use."
)
DEFAULT_LIMITATIONS = (
    "Trained on one small public dataset. Not validated on other hospitals or patient groups. "
    "Not yet reviewed by a person."
)


class RFService:
    def __init__(self):
        # Store generated model files under backend/artifacts/.
        self.artifact_dir = Path(__file__).resolve().parents[1] / "artifacts"
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.artifact_dir / "breast_cancer_rf.pt"
        self.client = None
        self.loaded_production_version = None

    def train(self, n_trees=5, max_depth=10, n_features=None):
        dataset = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            dataset.data,
            dataset.target,
            test_size=0.2,
            random_state=42,
            stratify=dataset.target,
        )

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("breast-cancer-rf")
        registry_client = MlflowClient(tracking_uri=tracking_uri)

        with mlflow.start_run() as run:
            mlflow.log_params({
                "n_trees":n_trees,
                "max_depth":max_depth,
                "n_features":n_features,
                "trained_samples":len(X_train),
            })

            client = RFClient(
                n_trees=n_trees,
                max_depth=max_depth,
                n_features=n_features,
            )
            client.fit(X_train, y_train)

            predictions = client.predict(X_test).numpy()
            accuracy = float((predictions == y_test).mean())
            mlflow.log_metric("accuracy", accuracy)

            client.save(self.model_path)
            mlflow.log_artifact(str(self.model_path), artifact_path="model")
            run_id = run.info.run_id

        registered_names = {
            model.name for model in registry_client.search_registered_models()
        }
        if MODEL_NAME not in registered_names:
            registry_client.create_registered_model(MODEL_NAME)

        model_version = registry_client.create_model_version(
            name=MODEL_NAME,
            source=f"runs:/{run_id}/model/{self.model_path.name}",
            run_id=run_id,
        )

        save_feature_baseline(
            model_name=MODEL_NAME,
            model_version=str(model_version.version),
            feature_values=X_train.tolist(),
        )

        save_risk_card(
            model_name=MODEL_NAME,
            model_version=str(model_version.version),
            intended_use=DEFAULT_INTENDED_USE,
            limitations=DEFAULT_LIMITATIONS,
            training_data=f"scikit-learn breast cancer dataset, {len(X_train)} training samples",
            metrics={"accuracy": accuracy, "test_samples": len(X_test)},
        )

        return accuracy, len(X_train), run_id, str(model_version.version)

    def predict(self, features: list[float]) -> dict:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        mlflow.set_tracking_uri(tracking_uri)
        registry_client = MlflowClient(tracking_uri=tracking_uri)

        production_model = registry_client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias="production"
        )

        version = str(production_model.version)

        if self.loaded_production_version != version:
            artifact_path = mlflow.artifacts.download_artifacts(
                artifact_uri=production_model.source
            )
            self.client = RFClient.load(artifact_path)
            self.loaded_production_version = version


        X = [features]

        prediction = self.client.predict(X)[0].item()
        probabilities = self.client.predict_proba(X)[0].tolist()
        classes = self.client.model.classes_.tolist()

        tree_votes = self.client.predict_tree_votes(X)[0].tolist()
        feature_importances = self.client.feature_importances_.tolist()

        return {
            "prediction": prediction,
            "classes": classes,
            "probabilities": probabilities,
            "tree_votes": tree_votes,
            "feature_importances": feature_importances,
            "model_name": MODEL_NAME,
            "model_version": version
        }

    def promote_model(self, version:str) ->str:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        registry_client = MlflowClient(tracking_uri=tracking_uri)

        registry_client.get_model_version(
            name=MODEL_NAME,
            version=version
        )

        registry_client.set_registered_model_alias(
            name=MODEL_NAME,
            alias="production",
            version=version
        )

        return version

    def list_models(self) -> list[dict]:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        registry_client = MlflowClient(tracking_uri=tracking_uri)

        model_versions = registry_client.search_model_versions(
            f"name='{MODEL_NAME}'"
        )
        try:
            production_version = str(
                registry_client.get_model_version_by_alias(
                    name=MODEL_NAME,
                    alias="production",
                ).version
            )
        except MlflowException:
            production_version = None
        summaries = []
        for mv in model_versions:
            run = registry_client.get_run(mv.run_id)
            summaries.append({
                "name": mv.name,
                "version": str(mv.version),
                "run_id": mv.run_id,
                "accuracy": run.data.metrics.get("accuracy"),
                "alias": ["production"] if str(mv.version) == production_version else []
            })

        return sorted(summaries, key=lambda item: int(item["version"]), reverse=True)