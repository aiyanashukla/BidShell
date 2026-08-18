# Data

## Source

**Shill Bidding Dataset**, UCI Machine Learning Repository, dataset id 562.
DOI: https://doi.org/10.24432/C5Z611
Repository page: https://archive.ics.uci.edu/dataset/562/shill+bidding+dataset

The dataset was built by researchers who scraped a large number of real eBay
auctions for a popular product and labeled bidding records as normal or
shill-bidding behavior.

## How to obtain it

The CSV is included in this folder (`Shill_Bidding_Dataset.csv`) so the
project runs out of the box. If you want to fetch it yourself instead of
using the copy in this repo, either:

**Option A — `ucimlrepo` package (official UCI loader):**

```bash
pip install ucimlrepo
python -c "
from ucimlrepo import fetch_ucirepo
import pandas as pd
ds = fetch_ucirepo(id=562)
df = pd.concat([ds.data.features, ds.data.targets], axis=1)
df.to_csv('data/Shill_Bidding_Dataset.csv', index=False)
"
```

**Option B — download directly from the UCI dataset page** linked above and
place the CSV at `data/Shill_Bidding_Dataset.csv`.

## Dataset statistics (measured directly from the file used in this project)

| | |
|---|---|
| Records | 6,321 |
| Raw columns | 13 (3 identifiers + 9 features + 1 target) |
| Duplicate rows | 0 |
| Missing values | 0 |
| Target variable | `Class` — 0 = legitimate bidding, 1 = shill bidding |
| Class distribution | 5,646 legitimate (89.3%) / 675 shill (10.7%) |

The target is imbalanced (~1 shill record for every 8.4 legitimate records),
which is why this project reports precision/recall/F1/ROC-AUC rather than
relying on accuracy alone (see main `README.md`).

## Column reference

| Column | Type | Meaning |
|---|---|---|
| `Record_ID` | identifier | Unique row id (dropped before modeling) |
| `Auction_ID` | identifier | Which auction the record belongs to (dropped before modeling, used only to derive `Auction_Bidder_Count`) |
| `Bidder_ID` | identifier | Anonymized bidder id (dropped before modeling, used only to derive `Bidder_Auction_Count`) |
| `Bidder_Tendency` | numeric [0,1] | How concentrated a bidder's activity is on a small number of sellers |
| `Bidding_Ratio` | numeric [0,1] | How often a bidder bids relative to total auction bids |
| `Successive_Outbidding` | numeric {0,0.5,1} | Whether a bidder repeatedly outbids themselves while winning |
| `Last_Bidding` | numeric [0,1] | Normalized time of the bidder's last bid |
| `Auction_Bids` | numeric [0,1] | Normalized total bid count in the auction |
| `Starting_Price_Average` | numeric [0,1] | Normalized comparison of the auction's starting price to similar auctions |
| `Early_Bidding` | numeric [0,1] | Normalized time of the bidder's first bid |
| `Winning_Ratio` | numeric [0,1] | Fraction of auctions the bidder actually wins |
| `Auction_Duration` | integer (days) | Length of the auction |
| `Class` | binary | Target: 0 = normal, 1 = shill bidder |

Full feature explanations (including the additional engineered features)
are in `src/feature_engineering.py`.
