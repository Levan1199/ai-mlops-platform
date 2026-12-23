import httpx
import os

def main():
    response = httpx.post(
        "http://127.0.0.1:8000/models/train",
        headers={"X-API-Key": os.environ["PLATFORM_ADMIN_KEY"]},
        json={"n_trees": 5,
              "max_depth": 10,
              "n_features": 5},
        timeout=120.0,

    )
    response.raise_for_status()
    result = response.json()
    print(f"Retraining succeeded. MLflow run: {result['run_id']}")
    print(f"Registered model version: {result['model_version']}")
    print(f"Accuracy: {result['accuracy']}")

if __name__ == "__main__":
    main() 


