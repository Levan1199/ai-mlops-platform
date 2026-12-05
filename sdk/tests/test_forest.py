import torch

from rf_platform.engine.forest import RandomForest


def test_forest_predict_and_predict_proba():
    X = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    y = torch.tensor([0, 0, 1, 1])

    forest = RandomForest(n_trees=3, n_features=1)
    forest.fit(X, y)

    predictions = forest.predict(X)
    probabilities = forest.predict_proba(X)

    assert predictions.shape == y.shape
    assert probabilities.shape == (len(y), 2)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(len(y)))