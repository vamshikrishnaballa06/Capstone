from pathlib import Path
from typing import Dict, Any

import pandas as pd


def read_orders(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def read_tickets(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> Dict[str, Any]:
    numeric = df.select_dtypes(include="number")
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "fully_duplicated_rows": int(df.duplicated().sum()),
        "numeric_describe": numeric.describe(),
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.drop_duplicates().copy()
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"], format="%d-%m-%Y", errors="raise"
    )

    rating_median = cleaned["restaurant_rating"].median()
    age_median = cleaned["customer_age"].median()
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(rating_median)
    cleaned["customer_age"] = cleaned["customer_age"].fillna(age_median)

    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower)
        | (cleaned["order_value_inr"] > upper)
    )

    cleaned = cleaned.drop_duplicates(subset=["order_id"], keep="first").reset_index(drop=True)
    if len(cleaned) != 4000:
        raise ValueError(f"Expected 4000 clean orders, got {len(cleaned)}")
    if cleaned.isna().sum().sum() != 0:
        raise ValueError("clean_orders returned missing values")
    if cleaned["order_id"].duplicated().any():
        raise ValueError("clean_orders retained duplicate order_id values")
    return cleaned
