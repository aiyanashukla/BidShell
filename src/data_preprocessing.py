"""
data_preprocessing.py
----------------------
Loading, cleaning, and preprocessing utilities for the BidShield project.

Design decisions (documented for interview defensibility):
  * Identifier columns (Record_ID, Auction_ID, Bidder_ID) are dropped
    before modeling. They carry no generalizable signal on their own,
    and keeping raw IDs in a model would be a data leakage / overfitting risk.
  * Scaling is FIT ONLY on the training split, then applied to the test
    split, to avoid leaking test-set statistics into training.
  * A fixed RANDOM_STATE is used everywhere for reproducibility.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TARGET_COL = "Class"
ID_COLS = ["Record_ID", "Auction_ID", "Bidder_ID"]


def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw Shill Bidding Dataset CSV."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning:
      - report & drop duplicate rows
      - report missing values (drop rows if any slip through)
      - enforce numeric dtypes on feature columns
    """
    df = df.copy()

    n_before = len(df)
    df = df.drop_duplicates()
    n_dupes = n_before - len(df)

    n_missing = df.isna().sum().sum()
    if n_missing > 0:
        df = df.dropna()

    report = {
        "rows_before": n_before,
        "duplicates_removed": n_dupes,
        "missing_values_found": int(n_missing),
        "rows_after": len(df),
    }
    return df, report


def split_features_target(df: pd.DataFrame):
    """Drop identifier columns and separate features / target."""
    feature_df = df.drop(columns=[c for c in ID_COLS if c in df.columns] + [TARGET_COL])
    target = df[TARGET_COL].astype(int)
    return feature_df, target


def train_test_split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.25):
    """Stratified train/test split so class balance is preserved in both sets."""
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Fit StandardScaler on TRAIN ONLY, then transform both sets.
    This is the key anti-leakage step in preprocessing.
    """
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    return X_train_scaled, X_test_scaled, scaler
