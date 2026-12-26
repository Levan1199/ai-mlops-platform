import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

from backend.app import search
from backend.app.main import app, rf_service

TEST_ADMIN_KEY = "test-admin-key"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("PLATFORM_ADMIN_KEY", TEST_ADMIN_KEY)
    with TestClient(app) as test_client:   # "with" runs lifespan -> init_db()
        yield test_client


def test_health_train_and_predict(client, tmp_path):
    admin_headers = {"X-API-Key": TEST_ADMIN_KEY}

    rf_service.model_path = tmp_path / "test_model.pt"

    health_response = client.get("/health")
    assert health_response.status_code == 200
    assert health_response.json() == {"status": "ok"}

    train_response = client.post(
        "/models/train",
        headers=admin_headers,
        json={"n_trees": 2, "max_depth": 3, "n_features": 5},
    )

    assert train_response.status_code == 200
    train_result = train_response.json()

    assert 0 <= train_result["accuracy"] <= 1
    assert train_result["trained_samples"] > 0
    assert train_result["run_id"]
    assert train_result["model_version"]

    model_version = train_result["model_version"]
    promote_response = client.post(
        f"/models/{model_version}/promote",
        headers=admin_headers,
    )
    assert promote_response.status_code == 200
    assert promote_response.json() == {
        "alias": "production",
        "version": model_version,
    }

    features = load_breast_cancer().data[0].tolist()
    predict_response = client.post(
        "/predict",
        json={"features": features},
    )

    assert predict_response.status_code == 200
    result = predict_response.json()
    assert result["prediction"] in result["classes"]
    assert len(result["probabilities"]) == len(result["classes"])
    assert abs(sum(result["probabilities"]) - 1.0) < 1e-6
    assert result["model_version"] == model_version


def test_promote_missing_version_returns_404(client):
    response = client.post(
        "/models/9999/promote",
        headers={"X-API-Key": TEST_ADMIN_KEY},
    )

    assert response.status_code == 404


def test_promote_without_key_returns_401(client):
    response = client.post("/models/9999/promote")

    assert response.status_code == 401


def test_risk_card_is_created_and_editable(client, tmp_path):
    admin_headers = {"X-API-Key": TEST_ADMIN_KEY}
    rf_service.model_path = tmp_path / "test_model.pt"

    # Training creates the card automatically.
    train_result = client.post(
        "/models/train",
        headers=admin_headers,
        json={"n_trees": 2, "max_depth": 3, "n_features": 5},
    ).json()
    card_url = f"/models/{train_result['model_version']}/risk-card"

    card_response = client.get(card_url)
    assert card_response.status_code == 200
    card = card_response.json()
    assert card["metrics"]["accuracy"] == pytest.approx(train_result["accuracy"])
    assert card["intended_use"]
    assert card["limitations"]

    # A person edits the two text fields.
    update_response = client.put(
        card_url,
        headers=admin_headers,
        json={"intended_use": "Test use", "limitations": "Test limits"},
    )
    assert update_response.status_code == 200
    updated_card = update_response.json()
    assert updated_card["intended_use"] == "Test use"
    assert updated_card["limitations"] == "Test limits"
    assert updated_card["metrics"] == card["metrics"]   # facts did not change


def test_missing_risk_card_returns_404(client):
    response = client.get("/models/9999/risk-card")

    assert response.status_code == 404


def test_edit_risk_card_without_key_returns_401(client):
    response = client.put(
        "/models/9999/risk-card",
        json={"intended_use": "Test use", "limitations": "Test limits"},
    )

    assert response.status_code == 401



def fake_embed(texts):
    # Stands in for the real embedding model, so tests need no download.
    return [[1.0] + [0.0] * 383 for _ in texts]


def test_reindex_includes_readme(client, monkeypatch):
    saved = []
    monkeypatch.setattr(search, "embed", fake_embed)
    # Collect the documents instead of overwriting the real index.
    monkeypatch.setattr(search, "replace_documents", saved.extend)

    response = client.post(
        "/search/reindex",
        headers={"X-API-Key": TEST_ADMIN_KEY},
    )

    assert response.status_code == 200
    assert response.json() == {"documents": len(saved)}
    assert any(source.startswith("README:") for source, _, _ in saved)


def test_reindex_without_key_returns_401(client):
    response = client.post("/search/reindex")

    assert response.status_code == 401


def test_search_returns_at_most_four_results(client, monkeypatch):
    monkeypatch.setattr(search, "embed", fake_embed)

    response = client.get("/search", params={"q": "What are the limits?"})

    assert response.status_code == 200
    assert len(response.json()) <= 4