"""
database.py -- Part A: SQLite Database Storage and SQL Query Execution.

What this module does:
1. Loads the cleaned CSV tables into a SQLite database (data/tataplay.db).
2. Reads the four required SQL queries from sql/queries.sql.
3. Executes each query against the SQLite database using Python's sqlite3
   and pandas, returning DataFrames for verification and reporting.
"""

import os
import re
import sqlite3
import pandas as pd


def build_sqlite_database(
    clean_dir=os.path.join("data", "clean"),
    db_path=os.path.join("data", "tataplay.db"),
):
    """
    Load cleaned CSV tables (subscribers, recharges, plans) into a SQLite database.

    Input:
        clean_dir (str): Folder containing data/clean/*.csv.
        db_path (str): Path where data/tataplay.db will be created/updated.

    Output:
        dict: Row counts written to each SQLite table.
    """
    # Make sure the parent folder (data/) exists before opening the SQLite file.
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    # Read the three cleaned CSVs created by data_cleaning.py.
    subs = pd.read_csv(os.path.join(clean_dir, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(clean_dir, "recharges.csv"))
    plans = pd.read_csv(os.path.join(clean_dir, "plans.csv"))

    # Connect to SQLite (creates the file if it does not exist) and write each table.
    # if_exists="replace" ensures re-running Part A rebuilds clean tables without duplicates.
    # index=False avoids adding pandas' unnamed row-index column into SQL tables.
    with sqlite3.connect(db_path) as conn:
        subs.to_sql("subscribers", conn, if_exists="replace", index=False)
        rech.to_sql("recharges", conn, if_exists="replace", index=False)
        plans.to_sql("plans", conn, if_exists="replace", index=False)

    return {
        "subscribers": int(len(subs)),
        "recharges": int(len(rech)),
        "plans": int(len(plans)),
    }


def load_named_queries(sql_path=os.path.join("sql", "queries.sql")):
    """
    Parse sql/queries.sql into a dictionary keyed by query name (Q1, Q2, Q3, Q4).

    Why we do this:
    Keeping SQL in a dedicated .sql file keeps queries clean and readable, while
    tagging each block with '-- NAME: Q1' lets Python extract and run each query
    individually.

    Input:
        sql_path (str): Path to sql/queries.sql.

    Output:
        dict[str, str]: Mapping from query name (e.g., "Q1") to SQL query string.
    """
    with open(sql_path, "r", encoding="utf-8") as f:
        sql_text = f.read()

    # Split the file whenever a line starts with '-- NAME: Qx'.
    pattern = re.compile(r"^--\s*NAME:\s*(Q\d+)\b.*$", re.MULTILINE)
    matches = list(pattern.finditer(sql_text))

    queries = {}
    for idx, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(sql_text)
        # Strip trailing semicolons and extra whitespace for clean sqlite3 execution.
        query_body = sql_text[start:end].strip().rstrip(";").strip()
        queries[name] = query_body

    return queries


def run_all_queries(
    db_path=os.path.join("data", "tataplay.db"),
    sql_path=os.path.join("sql", "queries.sql"),
):
    """
    Execute Q1, Q2, Q3, and Q4 against SQLite and verify Q1 with pandas.

    Input:
        db_path (str): Path to data/tataplay.db.
        sql_path (str): Path to sql/queries.sql.

    Output:
        dict: DataFrames for Q1, Q2, Q3, Q4 plus pandas verification for Q1.
    """
    queries = load_named_queries(sql_path=sql_path)

    with sqlite3.connect(db_path) as conn:
        # Execute each SQL query using pandas.read_sql_query so results come back as tidy tables.
        q1_df = pd.read_sql_query(queries["Q1"], conn)
        q2_df = pd.read_sql_query(queries["Q2"], conn)
        q3_df = pd.read_sql_query(queries["Q3"], conn)
        q4_df = pd.read_sql_query(queries["Q4"], conn)

        # Read clean tables to cross-check one row of Q1 using pandas groupby.
        subs = pd.read_sql_query("SELECT subscriber_id, plan_id FROM subscribers", conn)
        rech = pd.read_sql_query("SELECT subscriber_id, amount_inr, status FROM recharges", conn)
        plans = pd.read_sql_query("SELECT plan_id, plan_name FROM plans", conn)

    # Confirm Q1 using pandas merge + groupby on successful recharges only.
    succ = rech[rech["status"] == "success"]
    merged = succ.merge(subs, on="subscriber_id", how="inner").merge(plans, on="plan_id", how="inner")
    q1_pandas = (
        merged.groupby("plan_name", as_index=False)
        .agg(
            total_revenue_inr=("amount_inr", "sum"),
            avg_recharge_inr=("amount_inr", "mean"),
            distinct_subscribers=("subscriber_id", "nunique"),
        )
        .sort_values("total_revenue_inr", ascending=False)
        .reset_index(drop=True)
    )
    q1_pandas["avg_recharge_inr"] = q1_pandas["avg_recharge_inr"].round(2)

    return {
        "Q1": q1_df,
        "Q2": q2_df,
        "Q3": q3_df,
        "Q4": q4_df,
        "Q1_pandas_check": q1_pandas,
    }
