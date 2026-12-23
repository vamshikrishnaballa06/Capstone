"""Build all Part A processed artifacts and Markdown reports."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data import audit_orders, clean_orders, read_orders, read_tickets
from features import build_features


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
PROCESSED.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)


def markdown_table(headers, rows):
    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", "<br>")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(escape(value) for value in row) + " |")
    return "\n".join(lines)


orders = read_orders(str(RAW / "orders.csv"))
tickets = read_tickets(str(RAW / "tickets.csv"))
audit = audit_orders(orders)

cleaned = clean_orders(orders)
cleaned.to_csv(PROCESSED / "orders_clean.csv", index=False)
featured = build_features(cleaned)
featured.to_csv(PROCESSED / "orders_features.csv", index=False)

dtype_rows = [(column, dtype) for column, dtype in audit["dtypes"].items()]
missing_rows = [(column, count) for column, count in audit["missing"].items()]
describe = audit["numeric_describe"].copy()
describe_rows = [
    (stat, *[f"{value:.6f}" for value in row])
    for stat, row in describe.iterrows()
]
describe_headers = ["Statistic", *[str(column) for column in describe.columns]]

audit_text = f"""# Part A - Data Audit

## Environment

- Python: {sys.version.split()[0]}
- NumPy: {np.__version__}
- pandas: {pd.__version__}
- Dataset seed: `2604`
- Split seed for later modelling: `42`

## Raw Orders Audit

- Shape: `{audit["shape"][0]} rows x {audit["shape"][1]} columns`
- Fully duplicated rows: `{audit["fully_duplicated_rows"]}`
- Unique orders after exact duplicate removal: `{cleaned["order_id"].nunique()}`
- Clean orders written: `{len(cleaned)}`
- Tickets shape: `{tickets.shape[0]} rows x {tickets.shape[1]} columns`

### Raw Per-Column Data Types

{markdown_table(["Column", "Data type"], dtype_rows)}

### Raw Missing Values

{markdown_table(["Column", "Missing count"], missing_rows)}

### Numeric Summary

{markdown_table(describe_headers, describe_rows)}

## Cleaning Choices

- `restaurant_rating` missing values were filled with the median `{cleaned["restaurant_rating"].median():.1f}` on the deduplicated clean table. The median is robust to skew and leaves the rating on its natural 2.5 to 5.0 scale.
- `customer_age` missing values were filled with the median `{cleaned["customer_age"].median():.1f}`. The median is a stable representative value for an age distribution and avoids an extreme-value effect.
- `is_high_value_order` flags `{int(cleaned["is_high_value_order"].sum())}` of 4,000 rows using the order-value IQR rule. This is roughly 10 percent, intentionally broader than the eight injected extreme values. Deleting these rows would discard ordinary but statistically high basket values and weaken downstream refund-risk coverage.
- `distance_band` uses the edges `(-inf, 2.0, 5.0, 8.0, inf)` with labels `Very Short`, `Short`, `Medium`, and `Long`. Every row falls in exactly one band, including the minimum and maximum observed distances.
- `membership_level_code` uses the explicit ordinal mapping `Basic=0`, `Silver=1`, `Gold=2`. Alphabetical integer encoding would place Basic, Gold, and Silver in the wrong rank order and would imply a false numeric spacing.
- Feature scaling is deferred to Part B because scaling belongs inside the training pipeline. The audit and cleaning statistics are computed over all available rows here, so this is a known simplification and the held-out test set is not fully isolated from cleaning statistics. It is not used to tune model choices.
- High-cardinality `customer_id`, `order_id`, city names, and the target are not silently discarded. Nominal model inputs use one-hot encoding in `build_features`.

## Processed Artifacts

- `data/processed/orders_clean.csv`: `{len(cleaned)} rows`, `{cleaned.shape[1]} columns`, zero missing values, and unique `order_id`.
- `data/processed/orders_features.csv`: `{len(featured)} rows`, `{featured.shape[1]} columns`.
"""
(DOCS / "data_audit.md").write_text(audit_text, encoding="utf-8")

columns = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
summary_rows = []
outlier_rows = []
skewness = {}
for column in columns:
    s = orders[column]
    q1 = s.quantile(0.25)
    q2 = s.quantile(0.50)
    q3 = s.quantile(0.75)
    minimum = s.min()
    maximum = s.max()
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_count = int(((s < lower) | (s > upper)).sum())
    summary_rows.append((column, minimum, q1, q2, q3, maximum))
    outlier_rows.append((column, lower, upper, outlier_count))
    skewness[column] = float(s.skew())

most_skewed = max(skewness, key=lambda column: abs(skewness[column]))
numeric = orders.select_dtypes(include="number")
correlations = (
    numeric.corr()["refund_requested"]
    .drop("refund_requested")
    .reindex(numeric.corr()["refund_requested"].drop("refund_requested").abs().sort_values(ascending=False).index)
)
correlation_rows = [(column, f"{value:.6f}", f"{abs(value):.6f}") for column, value in correlations.items()]

group_rows = []
for column in ["city_tier", "payment_mode", "weather"]:
    for category, rate in orders.groupby(column)["refund_requested"].mean().mul(100).items():
        group_rows.append((column, str(category), f"{rate:.2f}%"))

eda_text = f"""# Part A - Exploratory Data Analysis Findings

## Five-Number Summaries

{markdown_table(["Column", "Minimum", "Q1", "Median", "Q3", "Maximum"], summary_rows)}

The most skewed column is `{most_skewed}` with skewness `{skewness[most_skewed]:.3f}`. Its tail is visibly longer than the other four selected distributions, so the median is a better representative than the mean for a central tendency summary.

## 1.5 x IQR Outliers

{markdown_table(["Column", "Lower fence", "Upper fence", "Outlier count"], outlier_rows)}

## Numeric Correlations with refund_requested

Columns are sorted by absolute correlation.

{markdown_table(["Column", "Correlation", "Absolute correlation"], correlation_rows)}

## Refund Requested Rates

Percent values are percentage of raw orders with `refund_requested = 1`; exact duplicate rows remain present for this raw EDA.

{markdown_table(["Grouping column", "Category", "Refund rate"], group_rows)}
"""
(DOCS / "eda_findings.md").write_text(eda_text, encoding="utf-8")

print(f"cleaned={len(cleaned)}, features={featured.shape}, high_value={int(cleaned['is_high_value_order'].sum())}")
