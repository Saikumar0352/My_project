"""
run_part_a.py -- Executable runner script for Part A (Data Foundation).

Runs:
1. Raw data auditing on data/raw/*.csv.
2. Cleaning of subscribers.csv and recharges.csv (without imputing missing values).
3. Saving cleaned CSVs to data/clean/.
4. Building SQLite database data/tataplay.db.
5. Running and displaying SQL queries Q1, Q2, Q3, Q4.
"""

import os
import sys


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data_cleaning import run_cleaning_pipeline
from src.database import build_sqlite_database, run_all_queries


def main():
    """Run all Part A tasks in order and print verification checkpoints."""
    print("=" * 70)
    print("PART A: DATA FOUNDATION — AUDIT, CLEAN, STORE, QUERY")
    print("=" * 70)

   
    results = run_cleaning_pipeline()
    audit = results["audit"]
    cp = audit["checkpoints"]
    cs = results["clean_summary"]

    print("\n--- 1. RAW DATASET OVERVIEWS ---")
    for key in ("subscribers", "recharges", "plans"):
        ov = audit["overviews"][key]
        print(f"\n[{ov['name']}] shape=({ov['rows']}, {ov['cols']})")
        print(ov["column_summary"].to_string())

    print("\n--- 2. RAW AUDIT CHECKPOINTS ---")
    print("Subscribers raw checkpoints:", cp["subscribers"])
    print("Recharges raw checkpoints:  ", cp["recharges"])

    print("\n--- 3. CLEANING SUMMARY & LOGS ---")
    print("Subscribers cleaning log:", results["subs_log"])
    print("Recharges cleaning log:  ", results["rech_log"])
    print(f"Clean subscribers rows:  {cs['subscribers_rows']}")
    print(f"Clean city counts:       {cs['city_counts']}")
    print(f"Clean auto_renew counts: {cs['auto_renew_counts']}")
    print(f"Remaining missing age:   {cs['missing_age_after_clean']}")
    print(f"Remaining missing pay:   {cs['missing_payment_mode_after_clean']}")
    print(f"Churned subscribers:     {cs['churned_count']} ({cs['churned_pct']}%)")
    print(f"Clean recharges rows:    {cs['recharges_rows']}")
    print(f"Clean status counts:     {cs['status_counts']}")
    print(f"Total successful INR:    {cs['total_successful_recharge_inr']:,.0f}")

  
    table_counts = build_sqlite_database()
    print("\n--- 4. SQLITE DATABASE CREATED ---")
    print("Loaded table row counts into data/tataplay.db:", table_counts)

   
    sql_results = run_all_queries()

    print("\n--- 5. SQL QUERY RESULTS ---")
    print("\n[Q1] Revenue by plan (SQL):")
    print(sql_results["Q1"].to_string(index=False))
    print("\n[Q1] Pandas groupby confirmation:")
    print(sql_results["Q1_pandas_check"].to_string(index=False))

    q2 = sql_results["Q2"]
    print(f"\n[Q2] Subscribers who never successfully recharged: {len(q2)} total, "
          f"{int((q2['tenure_months'] == 0).sum())} with tenure_months = 0")

    q3 = sql_results["Q3"]
    rank1_counts = (
        q3[q3["rank_val"] == 1]
        .groupby("city")["subscriber_id"]
        .count()
        .to_dict()
    )
    rownum1_counts = (
        q3[q3["row_num_val"] == 1]
        .groupby("city")["subscriber_id"]
        .count()
        .to_dict()
    )
    print("\n[Q3] Subscribers with RANK() = 1 per city:", rank1_counts)
    print("[Q3] Subscribers with ROW_NUMBER() = 1 per city:", rownum1_counts)
    print("[Q3] First 4 rows for Kolkata:")
    print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    print("\n[Q4] Running recharge total for TP00010:")
    print(sql_results["Q4"].to_string(index=False))


if __name__ == "__main__":
    main()
