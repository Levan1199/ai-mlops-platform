from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from rf_platform.client import RFClient


class RFService:
    def __init__(self):
        # Store generated model files under backend/artifacts/.
        self.artifact_dir = Path(__file__).resolve().parents[1] / "artifacts"
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.artifact_dir / "breast_cancer_rf.pt"
        self.client = None

    def train(self, n_trees=5, max_depth=10, n_features=None):
        dataset = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            dataset.data,
            dataset.target,
            test_size=0.2,
            random_state=42,
            stratify=dataset.target,
        )

        self.client = RFClient(
            n_trees=n_trees,
            max_depth=max_depth,
            n_features=n_features,
        )
        self.client.fit(X_train, y_train)

        predictions = self.client.predict(X_test).numpy()
        accuracy = float((predictions == y_test).mean())

        self.client.save(self.model_path)
        return accuracy, len(X_train)

    def predict(self, features: list[float]) -> dict:
        if self.client is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    "No trained model found. Train a model before predicting."
                )
            self.client = RFClient.load(self.model_path)

        X = [features]

        prediction = self.client.predict(X)[0].item()
        probabilities = self.client.predict_proba(X)[0].tolist()
        classes = self.client.model.classes_.tolist()

        return {
            "prediction": prediction,
            "classes": classes,
            "probabilities": probabilities,
        }