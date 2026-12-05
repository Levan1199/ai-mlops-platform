import torch

from rf_platform.engine.tree import DecisionTree


def test_tree_predicts_a_simple_split():
    # One feature: values below 2 belong to class 0; the rest to class 1.
    X = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    y = torch.tensor([0, 0, 1, 1])

    tree = DecisionTree()
    tree.fit(X, y)

    predictions = tree.predict(X)

    assert torch.equal(predictions, y)

def test_tree_predicts_one_class():
    X = torch.tensor([[0.0], [1.0], [2.0]])
    y = torch.tensor([1, 1, 1])

    tree = DecisionTree()
    tree.fit(X, y)

    predictions = tree.predict(X)

    assert tree.root.is_leaf_node()
    assert torch.equal(predictions, y)