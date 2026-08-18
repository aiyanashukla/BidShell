# BidShield | Online Auction Fraud Detection

Detecting shill bidding in online auctions using behavioral feature engineering, PCA, and classical ML classifiers (Logistic Regression & Decision Tree).

---

## Problem Statement

**Shill bidding** is a form of auction fraud where a seller (or an accomplice) places fake bids on their own item to artificially drive up the final price. Unlike obvious scams, shill bidding is designed to look like normal competitive bidding, which makes it hard to catch by eye and costly to buyers, who end up overpaying, and to auction platforms, who lose credibility if the practice becomes common.

This project builds a supervised classifier that flags a bidder's activity on a given auction as **legitimate** or **potential shill bidder**, using behavioral signals extracted from real eBay auction logs — no fabricated data, no fabricated results.

---

## Dataset

**Shill Bidding Dataset**, UCI Machine Learning Repository (id 562, DOI [10.24432/C5Z611](https://doi.org/10.24432/C5Z611)), built from real eBay auctions of a popular product.

| | |
|---|---|
| Records | 6,321 |
| Raw columns | 13 (3 identifiers + 9 behavioral features + 1 target) |
| Target | `Class` — 0 = legitimate, 1 = shill bidder |
| Class balance | 5,646 legitimate (89.3%) / 675 shill (10.7%) — imbalanced |
| Missing values / duplicates | 0 / 0 |

Full column reference and reproduction instructions: [`data/README.md`](data/README.md).

---

## Approach

1. **Data preprocessing** — clean the raw log, drop identifier columns (`Record_ID`, `Auction_ID`, `Bidder_ID`) before modeling, stratified 75/25 train/test split, `StandardScaler` fit **only on the training set** to avoid leakage.
2. **Feature engineering** — keep the dataset's native behavioral features (bidding ratio, successive outbidding, timing, etc.) and add 4 derived features built only from existing columns (see below). No feature was invented just to inflate accuracy.
3. **PCA** — dimensionality reduction/analysis on the standardized training features, used to inspect how much variance the behavioral signal actually carries and whether it helps a linear model.
4. **Logistic Regression** — the interpretable linear baseline.
5. **Decision Tree** — a shallow, regularized tree to capture nonlinear threshold behavior.
6. **Evaluation** — accuracy, precision, recall, F1, ROC-AUC, confusion matrices, and coefficient / feature-importance inspection.

### Feature engineering detail

The dataset's native features are already behavioral (not raw logs), so this project documents what each one captures and adds four additional derived features:

| Engineered feature | How it's built | Why it could indicate shill behavior |
|---|---|---|
| `Price_Driving_Score` | `Bidding_Ratio × Successive_Outbidding` | Combines "bids very often" with "repeatedly outbids self" — the two together are a stronger price-inflation signal than either alone |
| `Bid_Timing_Spread` | `Last_Bidding − Early_Bidding` | Captures how much of the auction window a bidder was active across; shill accounts often show a distinct early-in / quiet-late footprint |
| `Bidder_Auction_Count` | count of distinct auctions per `Bidder_ID` | A bidder who resurfaces across many auctions (often for the same seller) is more consistent with a recurring shill account than a one-off legitimate buyer |
| `Auction_Bidder_Count` | count of distinct bidders per `Auction_ID` | Auction-level context on how many participants an auction actually had |

> **Documented leakage note:** `Bidder_Auction_Count` and `Auction_Bidder_Count` are computed from the full auction log's structure (how many auctions/bidders appear) *before* the train/test split, since they don't use the target label — they're treated as structural auction properties rather than target-derived statistics. This is a deliberate, disclosed modeling choice, called out again in [Limitations](#limitations).

Full explanations of the native features live in `src/feature_engineering.py`.

---

## Architecture / Pipeline

```text
Auction Data (UCI Shill Bidding Dataset)
     ↓
Data Cleaning (duplicates, missing values, dtype checks)
     ↓
Behavioral Feature Engineering (+4 derived features)
     ↓
Feature Selection (drop identifier columns)
     ↓
Train / Test Split (stratified, 75/25)
     ↓
Feature Scaling (StandardScaler, fit on train only)
     ↓
PCA (explained variance analysis + 2D visualization)
     ↓
Classification
 ┌───────────────┐
 │ Logistic      │
 │ Regression    │
 └───────────────┘
 ┌───────────────┐
 │ Decision Tree │
 └───────────────┘
     ↓
Model Evaluation (accuracy, precision, recall, F1, ROC-AUC)
```

---

## Results

All numbers below are actual measurements from `python train.py` on this repository's data/code (see `results/metrics.json`), evaluated on the held-out 25% test split (1,581 records).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 98.10% | 85.28% | 99.41% | 91.80% | 0.9958 |
| Decision Tree | 97.66% | 82.35% | 99.41% | 90.08% | 0.9954 |
| Random Forest (optional) | 98.29% | 86.60% | 99.41% | 92.56% | 0.9988 |
| Logistic Regression (PCA, 8 components) | 97.72% | 83.42% | 98.22% | 90.22% | 0.9946 |

**A note on the resume claims this project started from:** an earlier version of this project's description cited ~97.5% accuracy for Logistic Regression and ~97.8% for the Decision Tree. The actual measured results here are close to those figures but not identical (98.10% and 97.66% respectively) — small differences from a different train/test split, scaling approach, or hyperparameters are expected and normal. **The numbers in the table above are the real, reproducible results from this repository — use those, not the earlier estimates.**

### PCA

- 13 standardized features were reduced with PCA.
- **8 of 13 components** are needed to reach ≥90% cumulative explained variance (92.6% at 8 components).
- The first two components alone visually separate a large majority of shill vs. legitimate points (see `results/figures/pca_2d_projection.png`), though with real overlap in the middle — consistent with shill bidding being designed to *look* like normal bidding.
- **Does PCA improve accuracy?** No — Logistic Regression trained on the 8 PCA components (97.72% accuracy, F1 0.902) performed slightly *worse* than Logistic Regression on the original 13 features (98.10% accuracy, F1 0.918). With only 13 well-engineered, low-dimensional features, PCA's main value here is **interpretability and redundancy analysis**, not a performance boost — this project does not claim otherwise.

---

## Visualizations

All figures are generated by `train.py` and saved to `results/figures/`:

- `class_distribution.png` — target class imbalance
- `feature_distributions.png` — per-feature KDE plots split by class
- `correlation_matrix.png` — correlation heatmap of native features + target
- `key_feature_comparison.png` — boxplots of the strongest behavioral features by class
- `pca_explained_variance.png` — scree plot + cumulative explained variance
- `pca_2d_projection.png` — 2D PCA scatter colored by class
- `confusion_matrix_*.png` — confusion matrix per model
- `roc_curves.png` — ROC curves, all models overlaid
- `logreg_coefficients.png` — Logistic Regression coefficients (standardized)
- `tree_feature_importance.png` / `rf_feature_importance.png` — tree-based feature importances

---

## Key Findings

- **`Successive_Outbidding` is by far the strongest signal** in both models. In Logistic Regression it has the largest positive standardized coefficient (+3.80); in the Decision Tree and Random Forest it's also the top-ranked feature by importance. This matches the domain intuition: a bidder repeatedly outbidding themselves while already winning is a hallmark shill pattern.
- **`Winning_Ratio`** is the second-strongest Logistic Regression coefficient (+2.04) — shill bidders bid a lot but rarely intend to actually win, so a persistently low winning ratio combined with high bidding activity is a strong combined signal.
- **Recall is high (99.4%) for both main models** at the cost of moderate precision (~82–85%) — with `class_weight="balanced"`, both models err toward flagging borderline cases as suspicious rather than missing real shill activity, which is the right trade-off for a fraud problem (see below).
- **Logistic Regression slightly outperforms the Decision Tree here** (98.10% vs 97.66% accuracy, 0.918 vs 0.901 F1). The engineered/native features already behave in a largely monotonic, close-to-linear way with respect to the shill label (e.g. more successive outbidding → more suspicious), which favors a linear model; the tree's advantage — capturing complex nonlinear interactions — matters less on this feature set.
- **Random Forest gives a modest further improvement** (98.29% accuracy, 0.926 F1, 0.999 ROC-AUC) by averaging many trees, confirming the single Decision Tree isn't leaving much performance on the table, just some variance.
- **PCA does not improve accuracy on this dataset** — see the PCA section above.

### Where each model makes mistakes

Both models' confusion matrices (`results/figures/confusion_matrix_*.png`) show the same pattern: very few false negatives (missed shill bidders), but a somewhat larger number of false positives — legitimate bidders who look statistically similar to shill bidders (e.g. a genuinely enthusiastic bidder who bids often and wins). This is visible in the PCA scatter plot too, where the two classes overlap in a middle region rather than separating cleanly.

### Coefficient / importance interpretation

- **Logistic Regression coefficients** are on standardized features, so their sign and relative magnitude directly indicate how much each feature pushes the shill-probability up (positive) or down (negative) per standard deviation of that feature. `Auction_Bids` is the one clearly negative coefficient (−0.17): auctions with more total bids from the full pool of bidders correlate slightly with *less* individual shill probability once the other features are accounted for, likely because genuinely popular/competitive auctions dilute any one bidder's suspicious footprint.
- **Decision Tree / Random Forest feature importance** measures how much each feature reduces impurity across all splits — it agrees with the Logistic Regression ranking on the top features (`Successive_Outbidding`, `Winning_Ratio`, `Bidder_Tendency`) but is less easily signed (importance says *how much* a feature matters, not which direction).

---

## Model Explanations (for the interview)

**Logistic Regression** — models `P(shill) = sigmoid(w·x + b)`, a linear decision boundary in the (standardized) feature space. It's the natural baseline for a binary classification problem like this: fast to train, coefficients are directly interpretable, and L2 regularization (`C` parameter) shrinks coefficients to control overfitting. `class_weight="balanced"` re-weights the loss so the minority shill class isn't drowned out by the ~89% legitimate class.

**Decision Tree** — repeatedly splits the feature space on single-feature thresholds (e.g. `Successive_Outbidding > 0.5`) to build an interpretable set of if/else rules. It can capture nonlinear relationships and interactions a linear model can't, at the cost of being prone to overfitting on small/noisy data — here that's controlled with `max_depth=5` and `min_samples_leaf=10`. Feature importance sums up how much each feature reduced impurity (Gini) across all its splits in the tree.

---

## Evaluation & the Precision/Recall Trade-off

This is a fraud detection problem, so accuracy alone would be misleading — with only 10.7% shill records, a model that always predicts "legitimate" would already score ~89% accuracy while catching zero fraud. That's why this project reports precision, recall, F1, and ROC-AUC for every model, and why both models were trained with `class_weight="balanced"`.

- **False negative** (missed shill bidder) lets fraud continue and buyers keep overpaying — the more costly error for a platform's trust and legal exposure.
- **False positive** (legitimate bidder flagged as suspicious) costs a manual review or a temporary restriction — a real cost, but usually recoverable.

Given that asymmetry, this project favors **high recall** (99.4% for both main models) even at some cost to precision (~82–85%) — catching nearly all real shill activity, accepting a moderate false-positive rate that a review process could absorb, rather than optimizing pure accuracy.

---

## Limitations

- **Dataset size and scope**: 6,321 records from auctions of a single popular product on one platform (eBay) at one point in time; behavior may not generalize to other product categories, price ranges, or auction platforms.
- **Class imbalance**: only 675 (10.7%) shill-labeled records; the model has less data to learn the full diversity of shill behavior than the majority class.
- **Feature engineering leakage caveat**: `Bidder_Auction_Count` and `Auction_Bidder_Count` are computed from the full dataset before the train/test split (documented above). This is defensible because they don't use the label, but it does mean the same bidder/auction can contribute structural information to both splits — a stricter setup would compute them from training data only and map unseen bidders to a fallback value.
- **Labels reflect one labeling methodology**: the original dataset's shill labels came from the researchers' own detection/labeling process, not verified ground truth from eBay itself — models trained here inherit any bias in that labeling.
- **Fraud behavior evolves**: shill bidders adapt to detection methods over time; a model trained on this snapshot could degrade as tactics change, and would need periodic retraining on newer data in a real deployment.

## Future Improvements

- Try gradient boosting (XGBoost / LightGBM) for a stronger nonlinear baseline.
- Add unsupervised anomaly detection (e.g. Isolation Forest, autoencoders) to catch shill patterns not represented in the labeled data.
- Engineer more temporal features if raw timestamped bid-level data (rather than pre-aggregated per-bidder features) becomes available.
- Validate on a larger, more recent, and more platform-diverse dataset.
- Add basic model monitoring (e.g. tracking prediction-distribution drift over time) if this were deployed.

---

## Project Structure

```text
BidShield/
│
├── data/
│   ├── Shill_Bidding_Dataset.csv
│   └── README.md
│
├── notebooks/
│   └── analysis.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── models.py
│   └── evaluation.py
│
├── results/
│   ├── metrics.json
│   └── figures/
│
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

---

## Reproducing this project

```bash
git clone <this-repo-url>
cd BidShield
pip install -r requirements.txt
python train.py
```

This regenerates every figure in `results/figures/` and the metrics in `results/metrics.json` from the raw CSV in `data/`, end to end, with a fixed random seed (`random_state=42`) for reproducibility. See `data/README.md` if you'd rather re-download the dataset yourself instead of using the copy in this repo.

For a narrated walkthrough of the same pipeline with inline EDA, see `notebooks/analysis.ipynb`.

---

## Resume Bullets (measured numbers only)

- Built an end-to-end fraud-detection ML pipeline (BidShield) on the UCI Shill Bidding Dataset (6,321 real eBay auction records), engineering behavioral features and applying PCA for dimensionality reduction analysis.
- Trained and compared Logistic Regression and Decision Tree classifiers to detect shill bidders, achieving 98.1% accuracy / 0.918 F1 (Logistic Regression) and 97.7% accuracy / 0.901 F1 (Decision Tree) on a held-out test set, with 99.4% recall on the minority fraud class.
- Diagnosed and addressed class imbalance (10.7% positive class) and precision/recall trade-offs in a fraud-detection context, prioritizing high recall via class-weighted models rather than optimizing for raw accuracy.

## Interview Story

> "I worked with real auction bidding data from the UCI Shill Bidding Dataset — about 6,300 eBay auction records. I engineered a few additional behavioral features on top of the dataset's existing bidder-behavior signals, like an interaction term combining bidding frequency and self-outbidding, and a couple of participation-count features. I used PCA to check how much of the variance was really needed to separate the classes — turned out 8 of 13 components got me to 90% — but PCA didn't actually improve accuracy over the full feature set, so I kept the original features for the final models. I then trained and compared Logistic Regression and a Decision Tree for the actual classification, since this is a fraud problem I cared more about recall than raw accuracy, so both models used class weighting, and I evaluated with precision, recall, F1, and ROC-AUC instead of just accuracy. Logistic Regression ended up performing best, at 98.1% accuracy and 99.4% recall, and the coefficients lined up with domain intuition — successive self-outbidding and a low winning ratio were the two strongest signals of shill behavior."
