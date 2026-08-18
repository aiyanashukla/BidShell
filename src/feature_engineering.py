"""
feature_engineering.py
------------------------
Behavioral feature engineering for shill bidding detection.

The UCI Shill Bidding Dataset already ships with several behavioral features
derived from raw eBay auction logs (Bidder_Tendency, Bidding_Ratio,
Successive_Outbidding, Last_Bidding, Auction_Bids, Starting_Price_Average,
Early_Bidding, Winning_Ratio, Auction_Duration). This module documents what
each of those means, and adds a small number of ADDITIONAL derived features
built strictly from columns that exist in the raw data (no fabricated
signal, no external data).

Design note on leakage: the two group-level features below
(Bidder_Auction_Count, Auction_Bidder_Count) are computed from the full
auction log's structural information (how many auctions a bidder appears
in; how many bidders an auction has). In a real deployment, this
information is known at scoring time once an auction closes/bid history
is available, so it is treated as a structural property of the data
rather than a target-derived statistic. It is computed before the
train/test split; this is a deliberate, documented modeling choice (not
an oversight) and is called out in the README limitations section.
"""

import pandas as pd

# ---------------------------------------------------------------------------
# Documentation of existing (native) behavioral features in the dataset.
# Used to auto-generate the README / notebook explanations.
# ---------------------------------------------------------------------------
NATIVE_FEATURE_DESCRIPTIONS = {
    "Bidder_Tendency": (
        "How concentrated a bidder's activity is across a small number of "
        "sellers. Shill bidders tend to work repeatedly with the same "
        "seller (collusion), so a high value can indicate suspicious "
        "seller-bidder pairing."
    ),
    "Bidding_Ratio": (
        "How frequently a bidder places bids relative to the total bids in "
        "an auction. Shill bidders bid unusually often to push the price up."
    ),
    "Successive_Outbidding": (
        "Whether a bidder repeatedly outbids themselves while already "
        "winning. This is a classic shill pattern: raising the price in "
        "small increments without any competitive need to do so."
    ),
    "Last_Bidding": (
        "Normalized time of a bidder's last bid relative to auction "
        "duration. Shill bidders often go quiet near the end (high value "
        "close to auction end minus their activity) to avoid winning."
    ),
    "Auction_Bids": (
        "Normalized total number of bids in the auction. Auctions with "
        "shill activity tend to attract abnormally high bid counts."
    ),
    "Starting_Price_Average": (
        "How the auction's starting price compares to similar auctions. "
        "Shill schemes often start with a low price to lure legitimate "
        "bidders in, then inflate it with fake bids."
    ),
    "Early_Bidding": (
        "Normalized time of a bidder's first bid. Shill bidders often bid "
        "early to establish presence and start driving up the price."
    ),
    "Winning_Ratio": (
        "Fraction of auctions a bidder actually wins. Shill bidders bid "
        "in many auctions but rarely intend to win, so this tends to be low."
    ),
    "Auction_Duration": (
        "Length of the auction in days. Included as context; not "
        "behavioral on its own, but interacts with timing features."
    ),
}

ENGINEERED_FEATURE_DESCRIPTIONS = {
    "Price_Driving_Score": (
        "Bidding_Ratio x Successive_Outbidding. Combines 'bids very "
        "often' with 'repeatedly outbids self' into a single interaction "
        "term — the two behaviors together are a stronger price-driving "
        "signal than either alone."
    ),
    "Bid_Timing_Spread": (
        "Last_Bidding minus Early_Bidding. Captures how much of the "
        "auction window a bidder was active across. Shill bidders often "
        "show a distinct timing footprint (early entry, then reduced "
        "late-stage activity) relative to legitimate bidders."
    ),
    "Bidder_Auction_Count": (
        "Number of distinct auctions a given Bidder_ID appears in across "
        "the whole log. A bidder who resurfaces across many auctions "
        "(often for the same seller) is more consistent with a shill "
        "account than a one-off legitimate buyer."
    ),
    "Auction_Bidder_Count": (
        "Number of distinct bidders participating in a given auction. "
        "Used as auction-level context: shill activity can inflate "
        "apparent competitiveness of an auction."
    ),
}


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived behavioral features to the cleaned dataframe."""
    df = df.copy()

    df["Price_Driving_Score"] = df["Bidding_Ratio"] * df["Successive_Outbidding"]
    df["Bid_Timing_Spread"] = df["Last_Bidding"] - df["Early_Bidding"]

    df["Bidder_Auction_Count"] = df.groupby("Bidder_ID")["Auction_ID"].transform("nunique")
    df["Auction_Bidder_Count"] = df.groupby("Auction_ID")["Bidder_ID"].transform("nunique")

    return df


def all_feature_descriptions() -> dict:
    """Combined dict of native + engineered feature explanations."""
    combined = {}
    combined.update(NATIVE_FEATURE_DESCRIPTIONS)
    combined.update(ENGINEERED_FEATURE_DESCRIPTIONS)
    return combined
