import torch
from sklearn import datasets
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
from rf_platform.engine.forest import RandomForest
from rf_platform.client import RFClient

if __name__ == "__main__":
    # Load two features so we can plot the decision regions.
    bc = datasets.load_breast_cancer()
    X_2d = bc.data[:, [0, 7]]  # mean radius and mean concave points
    y = bc.target

    X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
        X_2d, y, test_size=0.2, random_state=1234
    )

    # Train a small forest. n_features=1 picks one of the two features at each split.
    rf_2d = RandomForest(n_trees=4, max_depth=4, n_features=1)
    rf_2d.fit(X_tr2, y_tr2)

    client = RFClient(n_trees=4, max_depth=4, n_features=1)
    client.fit(X_tr2, y_tr2)

    client.save("breast_cancer_rf.pt")
    loaded_client = RFClient.load("breast_cancer_rf.pt")
    predictions = loaded_client.predict(X_te2)

    print(predictions[:5])

    # Make a grid covering the feature values; the model predicts a class at each point.
    x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
    y_min, y_max = X_2d[:, 1].min() - 0.02, X_2d[:, 1].max() + 0.02
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200),
    )
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    # Show each tree's regions and the forest's combined prediction.
    fig, axes = plt.subplots(1, rf_2d.n_trees + 1, figsize=(18, 4), sharey=True)

    for idx, tree in enumerate(rf_2d.trees):
        Z_tree = tree.predict(grid_points).numpy().reshape(xx.shape)
        axes[idx].contourf(xx, yy, Z_tree, alpha=0.3, cmap="coolwarm")
        axes[idx].scatter(
            X_te2[:, 0], X_te2[:, 1], c=y_te2,
            cmap="coolwarm", edgecolors="k", s=25,
        )
        axes[idx].set_title(f"Tree {idx + 1}")
        axes[idx].set_xlabel(bc.feature_names[0])

    Z_rf = rf_2d.predict(grid_points).numpy().reshape(xx.shape)
    axes[-1].contourf(xx, yy, Z_rf, alpha=0.3, cmap="coolwarm")
    axes[-1].scatter(
        X_te2[:, 0], X_te2[:, 1], c=y_te2,
        cmap="coolwarm", edgecolors="k", s=25,
    )
    axes[-1].set_title("Random Forest (Majority Vote)")
    axes[-1].set_xlabel(bc.feature_names[0])
    axes[0].set_ylabel(bc.feature_names[7])

    plt.tight_layout()
    plt.show()