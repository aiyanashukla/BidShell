"""
evaluation.py
--------------
Model evaluation metrics and visualizations for BidShield.

For fraud-detection-style problems, accuracy alone is misleading because
the positive class (shill bidder) is a minority. We therefore always
report precision, recall, F1, and ROC-AUC alongside accuracy, and discuss
the false-positive / false-negative trade-off explicitly.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

sns.set_style("whitegrid")
FIGSIZE = (7, 5)


def compute_metrics(model, X_test, y_test, model_name: str) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan,
    }
    return metrics, y_pred, y_proba


def plot_confusion_matrix(y_test, y_pred, model_name: str, save_path: str):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Legitimate", "Shill"], yticklabels=["Legitimate", "Shill"], ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return cm


def plot_roc_curves(results: dict, y_test, save_path: str):
    """results: {model_name: y_proba}"""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for name, y_proba in results.items():
        if y_proba is None:
            continue
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_logreg_coefficients(model, feature_names, save_path: str, top_n: int = 15):
    coefs = pd.Series(model.coef_[0], index=feature_names).sort_values()
    coefs = pd.concat([coefs.head(top_n // 2), coefs.tail(top_n // 2)])
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in coefs.values]
    ax.barh(coefs.index, coefs.values, color=colors)
    ax.set_xlabel("Coefficient (standardized features)")
    ax.set_title("Logistic Regression Coefficients")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return coefs


def plot_tree_feature_importance(model, feature_names, save_path: str, model_name: str):
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(importances.index, importances.values, color="#2ca02c")
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Feature Importance — {model_name}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return importances
