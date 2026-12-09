from rf_platform.engine.forest import RandomForest


class RFClient:
    def __init__(
        self,
        n_trees=5,
        max_depth=10,
        min_samples_split=2,
        n_features=None,
    ):
        self.model = RandomForest(
            n_trees=n_trees,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            n_features=n_features,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def save(self, path):
        self.model.save(path)

    @classmethod
    def load(cls, path):
        client = cls()
        client.model = RandomForest.load(path)
        return client

    def predict_tree_votes(self, X):
        return self.model.predict_tree_votes(X)

    @property
    def feature_importances_(self):
        return self.model.feature_importances_