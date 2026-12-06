"""
run_part_c.py -- Executable runner script for Part C (Segmentation & Revenue at Risk).

Runs:
1. K-means evaluation (K=2..8), K=4 profiling, manual new-subscriber check,
   and saves outputs/segments.csv.
2. Viewing-feature collinearity check, Linear/Ridge/Lasso spend modeling,
   and coefficient stability experiment.
3. Revenue-at-risk ranking and saves outputs/retention_priority.csv.
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.segmentation import run_segmentation
from src.spend_prediction import run_spend_modeling
from src.revenue_at_risk import build_retention_priority


def main():
    """Execute Part C end-to-end and print all required checkpoints."""
    print("=" * 70)
    print("PART C: SEGMENTS, SPEND MODEL AND REVENUE AT RISK")
    print("=" * 70)

  
    seg_res = run_segmentation(chosen_k=4)
    print("\n--- 1. K-MEANS EVALUATION (K=2..8) ---")
    print(seg_res["k_eval"].to_string(index=False))

    print(f"\n--- 2. CHOSEN K={seg_res['chosen_k']} PROFILES ---")
    print(seg_res["profiles"].to_string(index=False))

    nsc = seg_res["new_subscriber_check"]
    print("\n--- 3. MANUAL NEW-SUBSCRIBER ASSIGNMENT ---")
    print("Raw input:", nsc["raw_input"])
    print("Standardized values:", {k: round(v, 4) for k, v in nsc["standardized_values"].items()})
    print("Distances to centroids:")
    print(nsc["distances"].to_string(index=False))
    print(
        f"Manual nearest: {nsc['manual_nearest_id']} ({nsc['manual_nearest_name']}) | "
        f"kmeans.predict(): {nsc['kmeans_predict_id']} | Agrees: {nsc['agrees_with_predict']}"
    )
    print(f"Saved {seg_res['segments_rows']} rows to {seg_res['segments_path']}")

 
    spend_res = run_spend_modeling()
    print("\n--- 4. VIEWING FEATURE COLLINEARITY ---")
    print(spend_res["collinearity"]["corr_matrix"].round(3).to_string())
    print("\nPairs with |correlation| > 0.9:")
    for pair in spend_res["collinearity"]["high_pairs"]:
        print(f"  {pair['feature_1']} <-> {pair['feature_2']}: {pair['correlation']:.3f}")

    print("\n--- 5. SPEND PREDICTION MODELS (TRAIN/TEST SPLIT) ---")
    print("Split sizes:", spend_res["split_sizes"])
    for name, metrics in spend_res["models"].items():
        print(f"  {name}: {metrics}")
    print("\nLasso coefficients:")
    print(spend_res["lasso_coefficients"].to_string(index=False))
    print("Lasso exact-zero features:", spend_res["lasso_zero_features"])

    stab = spend_res["stability"]
    print("\n--- 6. STABILITY EXPERIMENT (hours_watched_per_week coef across 5x 80% samples) ---")
    print("LinearRegression coefs:", [round(c, 4) for c in stab["lr_hours_coefs"]])
    print("Ridge(alpha=30)  coefs:", [round(c, 4) for c in stab["ridge_hours_coefs"]])
    print(f"Population std (ddof=0) -> Linear: {stab['lr_std_ddof0']:.3f} | Ridge(30): {stab['ridge_std_ddof0']:.3f}")
    print(f"Sample std     (ddof=1) -> Linear: {stab['lr_std_ddof1']:.3f} | Ridge(30): {stab['ridge_std_ddof1']:.3f}")

   
    rar_res = build_retention_priority(spend_res["best_ridge_pipeline"])
    print("\n--- 7. TOP 15 REVENUE AT RISK (outputs/retention_priority.csv) ---")
    print(rar_res["priority_df"].to_string(index=False))
    print(f"\nSum of top-15 revenue at risk: INR {rar_res['total_revenue_at_risk_inr']:,.2f}")
    print(f"Actual churners in top 15:     {rar_res['actual_churners_in_top_15']} / 15")


if __name__ == "__main__":
    main()
