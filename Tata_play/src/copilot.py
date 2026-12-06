"""
copilot.py -- Part D Task 5: End-to-End Subscriber Retention Copilot.

What this module does:
1. Reads the 15 priority subscribers from outputs/retention_priority.csv.
2. For each subscriber, build_brief(subscriber_id):
   - Queries SQLite (data/tataplay.db) for subscriber attributes and recharge records.
   - Rebuilds the exact 16 ML features via shared src/features.py.
   - Loads outputs/churn_model.joblib, recomputes churn probability, and asserts
     4-decimal agreement with the saved probability.
   - Derives risk_band (High >= 0.40, Medium >= 0.20, Low < 0.20).
   - Reads segment_name from outputs/segments.csv.
   - Retrieves top-3 relevant policy chunks from ChromaDB (PolicyRAG).
   - Calls call_llm() with RETENTION BRIEF prompt, validates the JSON reply
     with Pydantic RetentionBrief (retrying up to 2 times on errors), and
     verifies subscriber_id, risk_band, and real policy_source consistency.
3. Saves all 15 validated briefs to outputs/retention_briefs.jsonl.
"""

import json
import os
import sqlite3
from typing import Literal
import joblib
import pandas as pd
from pydantic import BaseModel

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
from src.features import FEATURE_COLUMNS, build_feature_table
from src.llm_client import call_llm, get_stats, reset_stats
from src.policy_rag import PolicyRAG


class RetentionBrief(BaseModel):
    """
    Validated retention recommendation schema returned by the Copilot LLM.
    """

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(churn_probability):
    """
    Map churn probability to a business risk tier.

    Rules:
        >= 0.40 -> "High"
        >= 0.20 -> "Medium"
        <  0.20 -> "Low"
    """
    if churn_probability >= 0.40:
        return "High"
    if churn_probability >= 0.20:
        return "Medium"
    return "Low"


def build_brief(
    subscriber_id,
    db_path=os.path.join("data", "tataplay.db"),
    model_path=os.path.join("outputs", "churn_model.joblib"),
    segments_path=os.path.join("outputs", "segments.csv"),
    priority_path=os.path.join("outputs", "retention_priority.csv"),
    policies_dir=os.path.join("data", "policies"),
    rag_index=None,
    churn_model=None,
):
    """
    Build, verify, and validate one complete retention brief for a subscriber.

    Input:
        subscriber_id (str): Target subscriber ID (e.g., 'TP00798').
        db_path (str): Path to Part A SQLite database.
        model_path (str): Path to Part B saved churn pipeline.
        segments_path (str): Path to Part C segments.csv.
        priority_path (str): Path to Part C retention_priority.csv.
        policies_dir (str): Path to data/policies/.
        rag_index (PolicyRAG | None): Optional pre-built PolicyRAG instance.
        churn_model (Pipeline | None): Optional pre-loaded joblib churn model.

    Output:
        dict: Contains subscriber facts, recomputed churn probability,
              validated RetentionBrief dictionary, and attempts taken.
    """

    with sqlite3.connect(db_path) as conn:
        sub_df = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,),
        )
        rech_df = pd.read_sql_query(
            "SELECT * FROM recharges WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,),
        )
        
        sql_summary = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,
                COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
                ON s.subscriber_id = r.subscriber_id
                AND r.recharge_date <= '2026-03-31'
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            conn,
            params=(subscriber_id,),
        )

    if sub_df.empty:
        raise ValueError(f"Subscriber {subscriber_id} not found in {db_path}.")

 
    feat_df = build_feature_table(sub_df, rech_df)
    tenure_months = int(sql_summary.loc[0, "tenure_months"])
    n_failed_6m = int(sql_summary.loc[0, "n_failed_6m"])
    assert int(feat_df.loc[0, "n_failed_6m"]) == n_failed_6m, "SQL vs feature n_failed mismatch!"

    
    model = churn_model if churn_model is not None else joblib.load(model_path)
    recomputed_prob = float(model.predict_proba(feat_df[FEATURE_COLUMNS])[0, 1])

    priority_df = pd.read_csv(priority_path)
    prio_match = priority_df[priority_df["subscriber_id"] == subscriber_id]
    if not prio_match.empty:
        saved_prob = float(prio_match.iloc[0]["churn_probability"])
        assert abs(recomputed_prob - saved_prob) < 1e-4, (
            f"Probability mismatch for {subscriber_id}: saved={saved_prob}, recomputed={recomputed_prob}"
        )
        churn_prob = saved_prob
    else:
        churn_prob = recomputed_prob

    risk_band = derive_risk_band(churn_prob)

    
    segments_df = pd.read_csv(segments_path)
    seg_match = segments_df[segments_df["subscriber_id"] == subscriber_id]
    segment_name = str(seg_match.iloc[0]["segment_name"]) if not seg_match.empty else "Unknown"

   
    rag = rag_index if rag_index is not None else PolicyRAG(policies_dir=policies_dir)
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed_6m} failed recharges"
    )
    hits = rag.retrieve(query, k=3)
    policy_context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

   
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    system_msg = (
        "RETENTION BRIEF\n"
        "You are a retention specialist. Reply with one JSON object only, using ONLY "
        "the policy context below.\n"
        f"{parser.get_format_instructions()}"
    )
    
    user_msg = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(n_failed_6m)}\n"
        f"segment: {segment_name}\n\n"
        "POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    valid_policy_files = set(os.listdir(policies_dir))

  
    for attempt in range(1, 4):
        raw_reply = call_llm(messages, temperature=0.0, max_tokens=300)
        try:
            brief = parser.parse(raw_reply)
            if brief.subscriber_id != subscriber_id:
                raise OutputParserException(
                    f"subscriber_id mismatch: expected {subscriber_id}, got {brief.subscriber_id}"
                )
            if brief.risk_band != risk_band:
                raise OutputParserException(
                    f"risk_band mismatch: expected {risk_band}, got {brief.risk_band}"
                )
            if brief.policy_source not in valid_policy_files:
                raise OutputParserException(
                    f"policy_source '{brief.policy_source}' is not a valid file in {policies_dir}"
                )

            return {
                "subscriber_id": subscriber_id,
                "churn_probability": round(churn_prob, 6),
                "recomputed_probability": round(recomputed_prob, 6),
                "risk_band": risk_band,
                "tenure_months": int(tenure_months),
                "failed_recharges_6m": int(n_failed_6m),
                "segment": segment_name,
                "attempts": attempt,
                "valid": True,
                "brief": json.loads(brief.model_dump_json()),
            }
        except OutputParserException as exc:
            if attempt < 3:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})
            else:
                raise RuntimeError(
                    f"Failed to build valid RetentionBrief for {subscriber_id} after 3 attempts: {exc}"
                )


def run_retention_copilot(
    priority_path=os.path.join("outputs", "retention_priority.csv"),
    outputs_dir="outputs",
    rag_index=None,
):
    """
    Generate, validate, and save retention briefs for all 15 priority subscribers.

    Output:
        dict: Summary counts by validity, risk_band, recommended_action, policy_source,
              and output JSONL path.
    """
    os.makedirs(outputs_dir, exist_ok=True)
    priority_df = pd.read_csv(priority_path)
    model = joblib.load(os.path.join(outputs_dir, "churn_model.joblib"))
    rag = rag_index if rag_index is not None else PolicyRAG()

    mock_llm.reset()
    reset_stats()

    out_path = os.path.join(outputs_dir, "retention_briefs.jsonl")
    results = []

    with open(out_path, "w", encoding="utf-8") as f:
        for sid in priority_df["subscriber_id"]:
            item = build_brief(sid, rag_index=rag, churn_model=model)
            f.write(json.dumps(item) + "\n")
            results.append(item)

    stats = get_stats()
    risk_counts = pd.Series([r["risk_band"] for r in results]).value_counts().to_dict()
    action_counts = pd.Series([r["brief"]["recommended_action"] for r in results]).value_counts().to_dict()
    source_counts = pd.Series([r["brief"]["policy_source"] for r in results]).value_counts().to_dict()

    return {
        "total_briefs": len(results),
        "valid_briefs": sum(1 for r in results if r["valid"]),
        "risk_band_counts": risk_counts,
        "recommended_action_counts": action_counts,
        "policy_source_counts": source_counts,
        "rate_limits_recovered": stats["rate_limits_recovered"],
        "briefs": results,
        "out_path": out_path,
    }
