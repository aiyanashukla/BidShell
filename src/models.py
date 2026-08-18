"""
models.py
----------
Model definitions and training helpers.

Logistic Regression: linear baseline. Coefficients are directly
interpretable (sign + magnitude on standardized features tell you how
each behavioral feature pushes the shill-probability up or down).

Decision Tree: captures nonlinear thresholds and feature interactions
that a linear model cannot (e.g. "IF Successive_Outbidding is high AND
Bidding_Ratio > X"). Prone to overfitting, so depth is constrained.

Random Forest (optional): included only as a reference ensemble to see
whether averaging many trees meaningfully improves on the single tree.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42


def train_logistic_regression(X_train, y_train, C: float = 1.0):
    """
    L2-regularized Logistic Regression.
    C controls inverse regularization strength (smaller C = stronger
    regularization, which shrinks coefficients and reduces overfitting).
    class_weight='balanced' compensates for class imbalance (shill
    bidders are a minority class) by re-weighting the loss.
    """
    model = LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


def train_decision_tree(X_train, y_train, max_depth: int = 5, min_samples_leaf: int = 10):
    """
    Decision Tree with constrained depth and minimum leaf size to limit
    overfitting on a dataset of this size. class_weight='balanced' again
    compensates for the minority shill class.
    """
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, n_estimators: int = 200, max_depth: int = 8):
    """Optional ensemble model, used only as a comparison reference."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model
