"""
revenue_at_risk.py -- Part C: Revenue-at-Risk Prioritization.

What this module does:
1. Combines Part B churn probabilities (outputs/test_scores.csv),
   Part C segment labels (outputs/segments.csv), and the tuned Ridge spend model.
2. Predicts next-cycle spend for all 480 test subscribers.
3. Computes expected revenue at risk:
      revenue_at_risk_inr = churn_probability * predicted_next_recharge_inr
4. Ranks subscribers descending and saves the top 15 to
   outputs/retention_priority.csv.
"""

import os
import pandas as pd
from src.spend_prediction import SPEND_FEATURES


def build_retention_priority(
    best_ridge_pipe,
    clean_dir=os.path.join("data", "clean"),
    outputs_dir="outputs",
    top_n=15,
):
    """
    Compute revenue at risk for the 480 Part B test subscribers and save top 15.

    Input:
        best_ridge_pipe (Pipeline): Fitted StandardScaler + Ridge spend pipeline.
        clean_dir (str): Path to data/clean/.
        outputs_dir (str): Path to outputs/.
        top_n (int): Number of highest-risk subscribers to keep (default 15).

    Output:
        dict: Priority DataFrame, sum of revenue at risk, count of actual churners,
              and saved CSV path.
    """
    subs = pd.read_csv(os.path.join(clean_dir, "subscribers.csv"))
    test_scores = pd.read_csv(os.path.join(outputs_dir, "test_scores.csv"))
    segments = pd.read_csv(os.path.join(outputs_dir, "segments.csv"))


    merged = (
        test_scores.merge(subs, on="subscriber_id", how="left", suffixes=("", "_sub"))
        .merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id", how="left")
    )

    merged["predicted_next_recharge_inr"] = best_ridge_pipe.predict(merged[SPEND_FEATURES])

   
    merged["revenue_at_risk_inr"] = (
        merged["churn_probability"] * merged["predicted_next_recharge_inr"]
    )


    priority_cols = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
    top_df = (
        merged[priority_cols]
        .sort_values("revenue_at_risk_inr", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    
    top_df["predicted_next_recharge_inr"] = top_df["predicted_next_recharge_inr"].round(2)
    top_df["revenue_at_risk_inr"] = top_df["revenue_at_risk_inr"].round(2)

    out_path = os.path.join(outputs_dir, "retention_priority.csv")
    top_df.to_csv(out_path, index=False)

    return {
        "priority_df": top_df,
        "total_revenue_at_risk_inr": float(top_df["revenue_at_risk_inr"].sum()),
        "actual_churners_in_top_15": int(top_df["churned"].sum()),
        "out_path": out_path,
    }
