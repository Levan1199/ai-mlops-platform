import torch

from rf_platform.client import RFClient


def test_client_fit_save_and_load(tmp_path):
    X = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    y = torch.tensor([0, 0, 1, 1])

    client = RFClient(n_trees=3, n_features=1)
    client.fit(X, y)
    predictions = client.predict(X)

    model_path = tmp_path / "forest.pt"
    client.save(model_path)
    loaded_client = RFClient.load(model_path)

    assert torch.equal(loaded_client.predict(X), predictions)
    assert torch.equal(
        loaded_client.predict_proba(X),
        client.predict_proba(X),
    )