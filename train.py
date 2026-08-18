"""
train.py
---------
End-to-end BidShield pipeline:

  Raw CSV -> clean -> feature engineering -> feature selection
  -> train/test split -> scaling -> PCA (analysis) -> train models
  -> evaluate -> save figures + metrics to results/

Run from the repository root:
    python train.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

from src.data_preprocessing import (
    load_raw_data, clean_data, split_features_target,
    train_test_split_data, scale_features, RANDOM_STATE,
)
from src.feature_engineering import add_engineered_features, all_feature_descriptions
from src.models import train_logistic_regression, train_decision_tree, train_random_forest
from src.evaluation import (
    compute_metrics, plot_confusion_matrix, plot_roc_curves,
    plot_logreg_coefficients, plot_tree_feature_importance,
)

sns.set_style("whitegrid")

DATA_PATH = "data/Shill_Bidding_Dataset.csv"
FIG_DIR = "results/figures"
RESULTS_PATH = "results/metrics.json"

os.makedirs(FIG_DIR, exist_ok=True)


def savefig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path}")


def main():
    print("=" * 70)
    print("BidShield | Online Auction Fraud Detection — training pipeline")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load + clean
    # ------------------------------------------------------------------
    print("\n[1/8] Loading raw data...")
    raw_df = load_raw_data(DATA_PATH)
    print(f"  raw shape: {raw_df.shape}")

    df, clean_report = clean_data(raw_df)
    print(f"  clean report: {clean_report}")

    class_counts = df["Class"].value_counts().sort_index()
    class_pct = (class_counts / len(df) * 100).round(2)
    print(f"  class distribution: {class_counts.to_dict()} "
          f"({class_pct.to_dict()} %)")

    # ------------------------------------------------------------------
    # 2. EDA figures
    # ------------------------------------------------------------------
    print("\n[2/8] Generating EDA visualizations...")

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x="Class", data=df, hue="Class", palette=["#1f77b4", "#d62728"], legend=False, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Legitimate (0)", "Shill (1)"])
    ax.set_title("Class Distribution")
    for i, v in enumerate(class_counts.values):
        ax.text(i, v + 20, str(v), ha="center")
    savefig(fig, "class_distribution.png")

    native_features = [
        "Bidder_Tendency", "Bidding_Ratio", "Successive_Outbidding", "Last_Bidding",
        "Auction_Bids", "Starting_Price_Average", "Early_Bidding", "Winning_Ratio",
        "Auction_Duration",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    for ax, col in zip(axes.flatten(), native_features):
        sns.kdeplot(data=df, x=col, hue="Class", fill=True, common_norm=False,
                    palette=["#1f77b4", "#d62728"], ax=ax, legend=False)
        ax.set_title(col, fontsize=10)
    fig.suptitle("Feature Distributions by Class (blue=legitimate, red=shill)", y=1.02)
    savefig(fig, "feature_distributions.png")

    corr_cols = native_features + ["Class"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Matrix (native features + target)")
    savefig(fig, "correlation_matrix.png")

    key_features = ["Successive_Outbidding", "Bidding_Ratio", "Winning_Ratio", "Last_Bidding"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, col in zip(axes, key_features):
        sns.boxplot(x="Class", y=col, data=df, hue="Class", palette=["#1f77b4", "#d62728"], legend=False, ax=ax)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Legit", "Shill"])
        ax.set_title(col, fontsize=10)
    fig.suptitle("Key Behavioral Features: Legitimate vs Shill Bidders", y=1.03)
    savefig(fig, "key_feature_comparison.png")

    # ------------------------------------------------------------------
    # 3. Feature engineering
    # ------------------------------------------------------------------
    print("\n[3/8] Engineering behavioral features...")
    df_fe = add_engineered_features(df)
    engineered_cols = ["Price_Driving_Score", "Bid_Timing_Spread", "Bidder_Auction_Count", "Auction_Bidder_Count"]
    print(f"  added: {engineered_cols}")

    # ------------------------------------------------------------------
    # 4. Feature selection + train/test split
    # ------------------------------------------------------------------
    print("\n[4/8] Selecting features and splitting train/test...")
    X, y = split_features_target(df_fe)
    feature_names = list(X.columns)
    print(f"  final feature set ({len(feature_names)}): {feature_names}")

    X_train, X_test, y_train, y_test = train_test_split_data(X, y, test_size=0.25)
    print(f"  train: {X_train.shape}, test: {X_test.shape}")

    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # ------------------------------------------------------------------
    # 5. PCA analysis
    # ------------------------------------------------------------------
    print("\n[5/8] Running PCA...")
    pca_full = PCA(random_state=RANDOM_STATE).fit(X_train_scaled)
    explained = pca_full.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    n_components_90 = int(np.argmax(cumulative >= 0.90) + 1)
    print(f"  components needed for >=90% variance: {n_components_90} / {len(feature_names)}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(range(1, len(explained) + 1), explained, color="#1f77b4")
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Explained Variance Ratio")
    axes[0].set_title("Explained Variance per Component")

    axes[1].plot(range(1, len(cumulative) + 1), cumulative, marker="o", color="#d62728")
    axes[1].axhline(0.90, linestyle="--", color="gray", label="90% threshold")
    axes[1].axvline(n_components_90, linestyle="--", color="gray")
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Explained Variance")
    axes[1].set_title("Cumulative Explained Variance")
    axes[1].legend()
    savefig(fig, "pca_explained_variance.png")

    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    X_train_pca2 = pca_2d.fit_transform(X_train_scaled)
    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(X_train_pca2[:, 0], X_train_pca2[:, 1], c=y_train,
                          cmap="coolwarm", alpha=0.5, s=12)
    ax.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("2D PCA Projection (train set, colored by class)")
    legend1 = ax.legend(*scatter.legend_elements(), title="Class")
    ax.add_artist(legend1)
    savefig(fig, "pca_2d_projection.png")

    pca_n = PCA(n_components=n_components_90, random_state=RANDOM_STATE)
    X_train_pca = pca_n.fit_transform(X_train_scaled)
    X_test_pca = pca_n.transform(X_test_scaled)

    # ------------------------------------------------------------------
    # 6. Train models
    # ------------------------------------------------------------------
    print("\n[6/8] Training models...")
    print("  -- on ORIGINAL (scaled) feature space --")
    logreg = train_logistic_regression(X_train_scaled, y_train)
    tree = train_decision_tree(X_train_scaled, y_train)
    rf = train_random_forest(X_train_scaled, y_train)

    print("  -- on PCA-reduced feature space (for comparison) --")
    logreg_pca = train_logistic_regression(X_train_pca, y_train)

    # ------------------------------------------------------------------
    # 7. Evaluate
    # ------------------------------------------------------------------
    print("\n[7/8] Evaluating models...")
    all_metrics = []
    roc_inputs = {}

    for name, model, Xte in [
        ("Logistic Regression", logreg, X_test_scaled),
        ("Decision Tree", tree, X_test_scaled),
        ("Random Forest (optional)", rf, X_test_scaled),
        ("Logistic Regression (PCA)", logreg_pca, X_test_pca),
    ]:
        metrics, y_pred, y_proba = compute_metrics(model, Xte, y_test, name)
        all_metrics.append(metrics)
        roc_inputs[name] = y_proba
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plot_confusion_matrix(y_test, y_pred, name, os.path.join(FIG_DIR, f"confusion_matrix_{safe_name}.png"))
        print(f"  {name}: {metrics}")

    plot_roc_curves(roc_inputs, y_test, os.path.join(FIG_DIR, "roc_curves.png"))

    coefs = plot_logreg_coefficients(logreg, feature_names, os.path.join(FIG_DIR, "logreg_coefficients.png"))
    tree_importance = plot_tree_feature_importance(tree, feature_names, os.path.join(FIG_DIR, "tree_feature_importance.png"), "Decision Tree")
    rf_importance = plot_tree_feature_importance(rf, feature_names, os.path.join(FIG_DIR, "rf_feature_importance.png"), "Random Forest")

    # ------------------------------------------------------------------
    # 8. Save results
    # ------------------------------------------------------------------
    print("\n[8/8] Saving results...")
    results_table = pd.DataFrame(all_metrics).set_index("Model")
    results_table_rounded = results_table.round(4)
    print("\nFinal comparison table:\n")
    print(results_table_rounded.to_string())

    output = {
        "dataset": {
            "source": "UCI Machine Learning Repository — Shill Bidding Dataset (id=562)",
            "raw_rows": int(raw_df.shape[0]),
            "raw_columns": int(raw_df.shape[1]),
            "rows_after_cleaning": int(df.shape[0]),
            "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
            "class_distribution_pct": {str(k): float(v) for k, v in class_pct.items()},
        },
        "clean_report": clean_report,
        "features": {
            "final_feature_count": len(feature_names),
            "final_feature_names": feature_names,
            "engineered_features": engineered_cols,
        },
        "pca": {
            "components_for_90pct_variance": int(n_components_90),
            "total_original_features": len(feature_names),
            "explained_variance_ratio": [float(v) for v in explained],
            "cumulative_explained_variance": [float(v) for v in cumulative],
        },
        "train_test_split": {
            "test_size": 0.25,
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "random_state": RANDOM_STATE,
        },
        "results": results_table_rounded.reset_index().to_dict(orient="records"),
        "logreg_top_coefficients": coefs.round(4).to_dict(),
        "decision_tree_feature_importance": tree_importance.round(4).to_dict(),
        "random_forest_feature_importance": rf_importance.round(4).to_dict(),
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved metrics -> {RESULTS_PATH}")
    print(f"Saved figures -> {FIG_DIR}/")
    print("\nDone.")


if __name__ == "__main__":
    main()
