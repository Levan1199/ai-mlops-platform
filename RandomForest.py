import torch
from sklearn import datasets
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        # TODO: store all 5 attributes on self
        self.feature = feature
        self.threshold= threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        # TODO return True if self.value is not None
        return self.value is not None


class DecisionTree:
    def __init__(self, min_samples_split = 2, max_depth=100, n_features=None):
        # Store hyperparameters and init self.root=None
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.max_depth = max_depth
        self.root = None

    def _gini(self,y):
        # compute 1 - sum(p^2) 
        if len(y) == 0: return 0
        values, counts = torch.unique(y, return_counts=True)
        fractions = counts / len(y)

        return 1 - torch.sum(fractions**2)
        

    def _split(self, X_column, split_thresh):
        # return  left_idx and right_idx
        left_idxs = torch.where(X_column <= split_thresh)[0]
        right_idxs = torch.where(X_column > split_thresh)[0]

        return left_idxs, right_idxs

    def _best_split(self, X, y, feat_idxs):
        # loop over feat_idxs and candidate thresholds to find lowest gini 
        
        best_gini = float("inf")
        best_feature = None
        best_threshold = None

        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            uniq_vals = torch.unique(X_column)

            if len(uniq_vals) < 2:
                continue
            thresholds = (uniq_vals[1:] + uniq_vals[:-1]) / 2
            
            for thr in thresholds:
                left_idxs, right_idxs = self._split(X_column, thr)

                left_weight = len(left_idxs) / len(X_column)
                right_weight = len(right_idxs) / len(X_column)

                left_y = y[left_idxs]
                right_y = y[right_idxs]
                gini_score = left_weight * self._gini(left_y) + right_weight * self._gini(right_y)

                if gini_score < best_gini:
                    best_gini = gini_score
                    best_feature = int(feat_idx)
                    best_threshold = thr.item()

        return  best_feature, best_threshold

    def fit(self, X, y):
        X = torch.as_tensor(X, dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.long)
        self.n_features = X.shape[1] if not self.n_features else min(X.shape[1], self.n_features)

        self.root = self._grow_tree(X,y)


    def _grow_tree(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(torch.unique(y))

        if depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split:
            return Node(value=self._most_common_label(y))

        feat_idxs = torch.randperm(n_feats)[:self.n_features]

        best_feature, best_thresh = self._best_split(X, y, feat_idxs)
        if best_feature is None:
            return Node(value=self._most_common_label(y))

        left_idxs, right_idxs = self._split(X[:, best_feature], best_thresh)

        left = self._grow_tree(X[left_idxs], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs], y[right_idxs], depth + 1)

        return Node(best_feature, best_thresh, left, right)



    def _most_common_label(self, y):
        values, counts = torch.unique(y, return_counts=True)
        highest_count = torch.argmax(counts)

        return values[highest_count].item()

    def predict(self, X):
        X = torch.as_tensor(X, dtype=torch.float32)
        return torch.tensor([self._traverse_tree(x, self.root) for x in X])
        

    def _traverse_tree(self, x, node):
        if node.is_leaf_node(): return node.value

        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            return self._traverse_tree(x, node.right)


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

        self.trees = []
        for i in range(self.n_trees):
            X_sample, y_sample = self._bootstrap_samples(X,y)
            tree = DecisionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split, n_features=self.n_features)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
        

    def predict(self, X):
        tree_preds = torch.stack([tree.predict(X) for tree in self.trees])
        predictions = []

        for sample in range(tree_preds.shape[1]):
            votes = tree_preds[:, sample]
            vote, count = torch.unique(votes, return_counts=True) 

            winning_label = vote[torch.argmax(count)]
            predictions.append(winning_label.item())

        return torch.tensor(predictions)

if __name__ == "__main__":
# 1. Prepare 2D dataset
    bc = datasets.load_breast_cancer()
    X_2d = bc.data[:, [0, 7]]  # mean radius, mean concave points
    y = bc.target
    X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
        X_2d, y, test_size=0.2, random_state=1234
    )

    # 2. Train a 4-tree forest (n_features=1 forces each split to pick 1 of the 2 features)
    rf_2d = RandomForest(n_trees=4, max_depth=4, n_features=1)
    rf_2d.fit(X_tr2, y_tr2)

    # 3. Create background grid
    x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
    y_min, y_max = X_2d[:, 1].min() - 0.02, X_2d[:, 1].max() + 0.02
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200)
    )
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    # 4. Plot each tree + the combined Random Forest
    fig, axes = plt.subplots(1, rf_2d.n_trees + 1, figsize=(18, 4), sharey=True)

    for idx, tree in enumerate(rf_2d.trees):
        Z_tree = tree.predict(grid_points).numpy().reshape(xx.shape)
        axes[idx].contourf(xx, yy, Z_tree, alpha=0.3, cmap="coolwarm")
        axes[idx].scatter(X_te2[:, 0], X_te2[:, 1], c=y_te2, cmap="coolwarm", edgecolors="k", s=25)
        axes[idx].set_title(f"Tree {idx + 1}")
        axes[idx].set_xlabel(bc.feature_names[0])

    # Final panel: majority vote of all trees
    Z_rf = rf_2d.predict(grid_points).numpy().reshape(xx.shape)
    axes[-1].contourf(xx, yy, Z_rf, alpha=0.3, cmap="coolwarm")
    axes[-1].scatter(X_te2[:, 0], X_te2[:, 1], c=y_te2, cmap="coolwarm", edgecolors="k", s=25)
    axes[-1].set_title("Random Forest (Majority Vote)")
    axes[-1].set_xlabel(bc.feature_names[0])
    axes[0].set_ylabel(bc.feature_names[7])

    plt.tight_layout()
    plt.show()