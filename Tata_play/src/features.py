"""
features.py -- Shared Feature Engineering Module for Parts B, C, and D.

Why this module is separate:
Both Part B (model training and scoring) and Part D (the Retention Copilot
re-scoring subscribers from SQLite) must compute the exact same features in
the exact same way. Keeping the feature logic in one shared file guarantees
consistency and prevents training-serving skew.
"""

import numpy as np
import pandas as pd



SNAPSHOT_DATE = "2026-03-31"


TARGET_COLUMN = "churned"


LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr",
]


NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]


CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]


FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def compute_recharge_features(recharges_df, snapshot_date=SNAPSHOT_DATE):
    """
    Aggregate recharge history per subscriber as of the observation cutoff date.

    Input:
        recharges_df (pd.DataFrame): Cleaned recharges table with columns
            subscriber_id, recharge_date, status.
        snapshot_date (str): Cutoff date in YYYY-MM-DD format (default 2026-03-31).

    Output:
        pd.DataFrame: One row per subscriber found in recharges_df with columns:
            - subscriber_id
            - n_success_6m: count of successful recharges up to snapshot_date
            - n_failed_6m: count of failed recharges up to snapshot_date
            - recency_days: days between last successful recharge and snapshot_date
                            (NaN if the subscriber has no successful recharge)
    """
   
    rech = recharges_df.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    snap_dt = pd.Timestamp(snapshot_date)

   
    rech = rech[rech["recharge_date"] <= snap_dt].copy()

  
    rech["is_success"] = (rech["status"] == "success").astype(int)
    rech["is_failed"] = (rech["status"] == "failed").astype(int)

  
    counts = (
        rech.groupby("subscriber_id", as_index=False)
        .agg(
            n_success_6m=("is_success", "sum"),
            n_failed_6m=("is_failed", "sum"),
        )
    )

    
    succ_only = rech[rech["status"] == "success"]
    last_succ = (
        succ_only.groupby("subscriber_id", as_index=False)["recharge_date"]
        .max()
        .rename(columns={"recharge_date": "last_success_date"})
    )

    
    last_succ["recency_days"] = (snap_dt - last_succ["last_success_date"]).dt.days.astype(float)

    
    merged = counts.merge(
        last_succ[["subscriber_id", "recency_days"]],
        on="subscriber_id",
        how="left",
    )
    return merged


def build_feature_table(subs_df, recharges_df, snapshot_date=SNAPSHOT_DATE):
    """
    Join subscriber attributes with recharge-history features safely.

    Input:
        subs_df (pd.DataFrame): Cleaned subscribers table (or 1-row SQLite subset).
        recharges_df (pd.DataFrame): Cleaned recharges table.
        snapshot_date (str): Cutoff date in YYYY-MM-DD format (default 2026-03-31).

    Output:
        pd.DataFrame: Subscriber DataFrame enriched with n_success_6m, n_failed_6m,
                      and recency_days, with Python None converted to np.nan.
    """

    rech_feats = compute_recharge_features(recharges_df, snapshot_date=snapshot_date)

   
    df = subs_df.merge(rech_feats, on="subscriber_id", how="left")

   
    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)

    
    df = df.replace({None: np.nan})

    return df
