"""
run_part_d.py -- Executable runner script for Part D (Support Copilot).

Runs all 5 Part D tasks in order:
1. LLM client demonstrations (401, 404, truncation, statelessness, 429 recovery).
2. Prompt engineering & few-shot ticket classification (146 readable tickets).
3. Pydantic-validated ticket extraction with retry & manual_review (150 tickets).
4. ChromaDB policy RAG evaluation + chunk-size comparison (16 questions).
5. End-to-end Retention Copilot brief generation (15 priority subscribers).
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.llm_client import run_client_demonstrations
from src.ticket_classification import run_ticket_classification
from src.ticket_extraction import run_ticket_extraction
from src.policy_rag import run_policy_rag_evaluation
from src.copilot import run_retention_copilot


def main():
    """Execute all Part D pipelines and print every verification checkpoint."""
    print("=" * 70)
    print("PART D: SUPPORT COPILOT — CLIENT, PROMPTS, VALIDATION, RAG, BRIEFS")
    print("=" * 70)

   
    print("\n--- 1. LLM CLIENT DEMONSTRATIONS ---")
    d1 = run_client_demonstrations()
    print("401 demo:", d1["error_401"])
    print("404 demo:", d1["error_404"])
    print("Length truncation demo:", d1["truncation"])
    print("Stateless memory demo:", d1["stateless_check"])
    print("30-call rate-limit loop:", d1["rate_limit_loop_30_calls"])

    
    print("\n--- 2. TICKET CLASSIFICATION (146 READABLE TICKETS) ---")
    d2 = run_ticket_classification()
    print("Weak prompt:     ", d2["weak"])
    print("Zero-shot prompt:", d2["zero_shot"])
    print("Few-shot prompt: ", d2["few_shot"])
    print("\n4 tickets misclassified by few-shot prompt:")
    print(d2["misclassified_few_shot"].to_string(index=False))

   
    print("\n--- 3. VALIDATED TICKET EXTRACTION (150 TICKETS) ---")
    d3 = run_ticket_extraction()
    print("Pydantic 3 hand-made checks:", d3["validation_demo"])
    print("Extraction summary:", {k: v for k, v in d3.items() if k != "validation_demo"})

 
    print("\n--- 4. POLICY RAG & CHUNK-SIZE COMPARISON ---")
    d4 = run_policy_rag_evaluation()
    print("Chunk counts (400/60):", d4["chunk_counts_400"], "total=", d4["total_chunks_400"])
    print(f"Top-3 file hits: {d4['top3_file_hits_12']}/12 | Top-1 file hits: {d4['top1_file_hits_12']}/12")
    print(f"Answerable top-1 sim range: {d4['answerable_sim_min']} to {d4['answerable_sim_max']} (mean {d4['answerable_sim_mean']})")
    print(f"Unanswerable top-1 sims:    {d4['unanswerable_sims']}")
    print(f"Keyword baseline top-1:     {d4['keyword_baseline_top1_12']}/12")
    print(f"Rejection threshold:        {d4['calibrated_threshold']} (margin={d4['threshold_margin']})")
    print(f"Grounded answer fact hits:  {d4['grounded_fact_hits_12']}/12 | Unanswerable fallbacks: {d4['unanswerable_fallbacks_4']}/4")
    print(f"Ungrounded distinct reply:  {d4['unique_ungrounded_answers']}")
    print("Chunk size 200/30 comparison:", d4["chunk_200_comparison"], "| 400/60 top3_fact_hits=", d4["top3_fact_hits_400_12"])
    print("\nRAG 16-question similarity summary:")
    print(d4["eval_table"][["expected_file", "top1_source", "top1_similarity", "hit_at_3"]].to_string(index=False))

   
    print("\n--- 5. RETENTION COPILOT BRIEFS (TOP 15 SUBSCRIBERS) ---")
    d5 = run_retention_copilot(rag_index=d4["rag_400_instance"])
    print(f"Valid briefs: {d5['valid_briefs']}/{d5['total_briefs']}")
    print("Risk band counts:", d5["risk_band_counts"])
    print("Recommended action counts:", d5["recommended_action_counts"])
    print("Policy source counts:", d5["policy_source_counts"])
    print("Rate limits recovered:", d5["rate_limits_recovered"])
    print("\nGenerated briefs:")
    for item in d5["briefs"]:
        b = item["brief"]
        print(
            f"  {item['subscriber_id']} | prob={item['churn_probability']:.4f} | "
            f"band={item['risk_band']} | tenure={item['tenure_months']} | "
            f"failed={item['failed_recharges_6m']} | seg={item['segment']} | "
            f"action={b['recommended_action']} | src={b['policy_source']}"
        )


if __name__ == "__main__":
    main()
