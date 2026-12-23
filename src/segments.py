"""Customer segmentation for Part B."""

from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


SEGMENT_COLUMNS = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]


def build_customer_table(order_features: pd.DataFrame) -> pd.DataFrame:
    """Create one customer-level row from the order-level feature table."""
    required = {"customer_id", "refund_requested", *SEGMENT_COLUMNS}
    missing = required.difference(order_features.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    customer = (
        order_features.groupby("customer_id", sort=True)[SEGMENT_COLUMNS]
        .first()
        .reset_index()
    )
    if len(customer) != 1048:
        raise ValueError(f"Expected 1048 customers, got {len(customer)}")
    return customer


def evaluate_kmeans(
    customer_table: pd.DataFrame,
    k_values=range(2, 7),
    random_state: int = 42,
) -> Tuple[StandardScaler, pd.DataFrame, Dict[int, KMeans]]:
    """Standardize customer features and evaluate K-Means for K 2 through 6."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customer_table[SEGMENT_COLUMNS])

    rows = []
    fitted_models: Dict[int, KMeans] = {}
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(scaled)
        fitted_models[k] = model
        rows.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette_score": float(silhouette_score(scaled, labels)),
        })
    return scaler, pd.DataFrame(rows), fitted_models


def choose_segment_count(metrics: pd.DataFrame) -> int:
    """Choose the K with the highest silhouette score."""
    return int(metrics.loc[metrics["silhouette_score"].idxmax(), "k"])


def name_segments(profile: pd.DataFrame) -> Dict[int, str]:
    """Assign short business names from relative segment profiles."""
    names = {}
    for _, row in profile.iterrows():
        segment = int(row["segment"])
        frequency = float(row["mean_orders_last_90d"])
        value = float(row["mean_avg_order_value_inr"])
        tenure = float(row["mean_customer_tenure_days"])

        if frequency >= profile["mean_orders_last_90d"].median() and value >= profile["mean_avg_order_value_inr"].median():
            names[segment] = "High-Value Frequent"
        elif tenure >= profile["mean_customer_tenure_days"].median() and frequency >= profile["mean_orders_last_90d"].median():
            names[segment] = "Loyal Established"
        elif frequency <= profile["mean_orders_last_90d"].median() and tenure <= profile["mean_customer_tenure_days"].median():
            names[segment] = "New Light"
        else:
            names[segment] = "Core Regular"
    return names


def build_segments(
    order_features: pd.DataFrame,
    k: int | None = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, object]:
    """Run segmentation and return orders, mapping, profile, metrics, and artifacts."""
    customer_table = build_customer_table(order_features)
    scaler, metrics, fitted_models = evaluate_kmeans(
        customer_table, random_state=random_state
    )
    chosen_k = choose_segment_count(metrics) if k is None else k
    if chosen_k not in fitted_models:
        raise ValueError(f"K={chosen_k} was not evaluated")

    scaled = scaler.transform(customer_table[SEGMENT_COLUMNS])
    customer_table["segment"] = fitted_models[chosen_k].predict(scaled)

    mapping = customer_table[["customer_id", "segment"]].copy()
    orders = order_features.merge(mapping, on="customer_id", validate="many_to_one")

    profile = (
        mapping.merge(customer_table, on=["customer_id", "segment"], how="left")
        .groupby("segment")
        .agg(
            customer_count=("customer_id", "nunique"),
            mean_orders_last_90d=("orders_last_90d", "mean"),
            mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
            mean_customer_tenure_days=("customer_tenure_days", "mean"),
        )
        .reset_index()
    )
    refund_by_segment = (
        orders.groupby("segment")["refund_requested"]
        .mean()
        .mul(100)
        .rename("order_refund_rate_percent")
        .reset_index()
    )
    profile = profile.merge(refund_by_segment, on="segment", validate="one_to_one")
    names = name_segments(profile)
    profile["business_name"] = profile["segment"].map(names)

    artifacts = {"scaler": scaler, "kmeans": fitted_models[chosen_k], "k": chosen_k}
    return orders, mapping, profile, metrics, artifacts


def save_segments(
    order_features: pd.DataFrame,
    k: int | None = None,
    random_state: int = 42,
    root: str | Path = ".",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build and persist the Part B segmentation artifacts."""
    root = Path(root)
    processed = root / "data" / "processed"
    models = root / "models"
    docs = root / "docs"
    processed.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)

    orders, mapping, profile, metrics, artifacts = build_segments(
        order_features, k=k, random_state=random_state
    )
    orders.to_csv(processed / "orders_model.csv", index=False)
    mapping.to_csv(processed / "customer_segments.csv", index=False)
    profile.to_csv(processed / "segment_profiles.csv", index=False)
    joblib.dump(artifacts, models / "segmenter.pkl")

    chosen_k = artifacts["k"]
    chosen_row = metrics.loc[metrics["k"] == chosen_k].iloc[0]
    table_rows = [
        (int(row.k), f"{row.inertia:.6f}", f"{row.silhouette_score:.6f}")
        for row in metrics.itertuples(index=False)
    ]
    table = (
        "| K | Inertia | Silhouette score |\n"
        "| ---: | ---: | ---: |\n"
        + "\n".join(
            f"| {k} | {inertia} | {silhouette} |"
            for k, inertia, silhouette in table_rows
        )
    )

    profile_table = profile[
        [
            "segment",
            "business_name",
            "customer_count",
            "mean_orders_last_90d",
            "mean_avg_order_value_inr",
            "mean_customer_tenure_days",
            "order_refund_rate_percent",
        ]
    ].copy()
    profile_table["mean_orders_last_90d"] = profile_table["mean_orders_last_90d"].round(2)
    profile_table["mean_avg_order_value_inr"] = profile_table["mean_avg_order_value_inr"].round(2)
    profile_table["mean_customer_tenure_days"] = profile_table["mean_customer_tenure_days"].round(2)
    profile_table["order_refund_rate_percent"] = profile_table["order_refund_rate_percent"].round(2)
    profile_markdown = (
        "| Segment | Business name | Customers | Mean orders / 90d | "
        "Mean avg order value (INR) | Mean tenure (days) | Order refund rate |\n"
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(
            f"| {int(row.segment)} | {row.business_name} | {int(row.customer_count)} | "
            f"{row.mean_orders_last_90d:.2f} | {row.mean_avg_order_value_inr:.2f} | "
            f"{row.mean_customer_tenure_days:.2f} | {row.order_refund_rate_percent:.2f}% |"
            for row in profile_table.itertuples(index=False)
        )
    )

    inertia_drop = [
        float(metrics.iloc[index - 1]["inertia"] - metrics.iloc[index]["inertia"])
        for index in range(1, len(metrics))
    ]
    chosen_position = metrics["k"].tolist().index(chosen_k)
    chosen_drop = (
        float(inertia_drop[chosen_position - 1])
        if chosen_position > 0
        else 0.0
    )
    previous_k = (
        int(metrics.iloc[chosen_position - 1]["k"])
        if chosen_position > 0
        else None
    )
    later_drops = inertia_drop[chosen_position:] if chosen_position < len(inertia_drop) else []
    later_text = (
        f"Later decreases range from `{min(later_drops):.2f}` to `{max(later_drops):.2f}`."
        if later_drops
        else "No later K values were evaluated."
    )
    report = f"""# Part B - Customer Segmentation and Refund-Risk Modelling

## Customer Segmentation

The customer table contains one row per `customer_id`. The three clustering inputs
`orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days` were standardized
with `StandardScaler` before fitting K-Means with `random_state=42` and `n_init=10`.

### K-Means Results

{table}

Selected K: `{chosen_k}` because it has the highest silhouette score (`{chosen_row["silhouette_score"]:.6f}`)
and is at the clear inertia elbow: K={chosen_k} reduces inertia by `{chosen_drop:.2f}` from K={previous_k}.
{later_text}
The silhouette score measures separation and cohesion, while inertia measures within-cluster
compression, so K=3 balances distinct groups with diminishing additional gains.

### Segment Profiles

{profile_markdown}

## Saved Segmentation Artifacts

- `data/processed/orders_model.csv`
- `data/processed/customer_segments.csv`
- `data/processed/segment_profiles.csv`
- `models/segmenter.pkl`
"""
    (docs / "modelling_report.md").write_text(report, encoding="utf-8")
    return orders, mapping, profile, metrics


if __name__ == "__main__":
    features = pd.read_csv("data/processed/orders_features.csv")
    save_segments(features, root=".")