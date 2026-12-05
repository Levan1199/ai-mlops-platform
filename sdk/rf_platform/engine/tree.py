import torch
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        self.feature = feature
        self.threshold= threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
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
