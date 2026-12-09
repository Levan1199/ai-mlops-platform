
import torch
from rf_platform.engine.tree import DecisionTree

class RandomForest:
    def __init__(self, n_trees=5, max_depth=10, min_samples_split=2, n_features=None):
        self.n_trees = n_trees
        self.max_depth=max_depth
        self.min_samples_split=min_samples_split
        self.n_features=n_features      

    def _bootstrap_samples(self, X, y):
        n_samples = X.shape[0]
        idxs = torch.randint(0, n_samples, (n_samples,))
        return X[idxs], y[idxs]

    def fit(self, X, y):
        X = torch.as_tensor(X, dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.long)

        self.classes_ = torch.unique(y, sorted=True)
        self.n_features_in_ = X.shape[1]

        self.trees = []
        for i in range(self.n_trees):
            X_sample, y_sample = self._bootstrap_samples(X,y)
            tree = DecisionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split, n_features=self.n_features)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
    
    def predict_proba(self, X):
        tree_preds = torch.stack([tree.predict(X) for tree in self.trees])
        probs = [(tree_preds == c).float().mean(dim=0) for c in self.classes_]

        return torch.stack(probs, dim=1)


    def predict(self, X):
        tree_preds = torch.stack([tree.predict(X) for tree in self.trees])
        predictions = []

        for sample in range(tree_preds.shape[1]):
            votes = tree_preds[:, sample]
            vote, count = torch.unique(votes, return_counts=True) 

            winning_label = vote[torch.argmax(count)]
            predictions.append(winning_label.item())

        return torch.tensor(predictions)

    def save(self, path):
        torch.save(self, path)

    @classmethod
    def load(cls, path):
        return torch.load(path, weights_only=False)

    def predict_tree_votes(self, X):
        X = torch.as_tensor(X, dtype=torch.float32)
        tree_preds = [tree.predict(X) for tree in self.trees]
        return torch.stack(tree_preds).T

    @property
    def feature_importances_(self):
        importances = torch.zeros(self.n_features_in_)

        def count_splits(node):
            if node is None or node.is_leaf_node():
                return
            importances[node.feature] += 1
            count_splits(node.left)
            count_splits(node.right)

        for tree in self.trees:
            count_splits(tree.root)

        total = importances.sum()
        if total > 0:
            importances /= total

        return importances