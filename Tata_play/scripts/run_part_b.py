"""
run_part_b.py -- Executable runner script for Part B (Churn Prediction).

Runs the full leakage-free ML pipeline, prints every evaluation checkpoint,
and creates outputs/churn_model.joblib and outputs/test_scores.csv.
"""

import os
import sys


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.churn_prediction import run_part_b_pipeline


def main():
    """Execute Part B and print all checkpoints for verification."""
    print("=" * 70)
    print("PART B: CHURN PREDICTION YOU CAN TRUST")
    print("=" * 70)

    res = run_part_b_pipeline()

    print("\n--- 1. CLASS BALANCE & RECHARGE FEATURES ---")
    print("Class balance:", res["class_balance"])
    print("Missing recency_days count:", res["recency_missing_count"])
    print("Split summary:", res["split_summary"])

    print("\n--- 2. DATA LEAKAGE EXPERIMENT (VALIDATION SET) ---")
    wl = res["leakage_results"]["with_leakage"]
    wol = res["leakage_results"]["without_leakage"]
    print(f"With leakage    -> accuracy={wl['accuracy']:.3f}, f1={wl['f1']:.3f}")
    print(f"Without leakage -> accuracy={wol['accuracy']:.3f}, f1={wol['f1']:.3f}")

    print("\n--- 3. PREPROCESSING (FITTED ON TRAIN ONLY) ---")
    print(res["preprocessing_info"])

    print("\n--- 4. BASELINE, DEFAULT MODELS & TREE DEPTH SWEEP ---")
    maj = res["majority_metrics"]
    print(f"Majority baseline -> accuracy={maj['accuracy']:.3f}, f1={maj['f1']:.3f}")
    lrd = res["lr_default_val"]
    print(f"Default LogReg    -> acc={lrd['accuracy']:.3f}, prec={lrd['precision']:.3f}, "
          f"rec={lrd['recall']:.3f}, f1={lrd['f1']:.3f}")
    dtu = res["dt_unrestricted"]
    print(f"Unrestricted Tree -> train_acc={dtu['train_accuracy']:.3f}, val_f1={dtu['val_metrics']['f1']:.3f}")
    rfd = res["rf_default"]
    print(f"Default RF        -> train_acc={rfd['train_accuracy']:.3f}, val_f1={rfd['val_metrics']['f1']:.3f}")
    print("\nDecision Tree depth sweep (1..10):")
    print(res["depth_sweep"].to_string(index=False))

    print("\n--- 5. GRIDSEARCHCV TUNING (5-FOLD STRATIFIED CV ON TRAIN) ---")
    ts = res["tuning_summary"]
    print(f"LogReg: {ts['lr_combinations']} combos ({ts['lr_total_fits']} fits) | "
          f"best={ts['lr_best_params']} | CV F1={ts['lr_best_cv_f1']:.3f} (std={ts['lr_best_cv_std']:.3f})")
    print("LogReg CV scores by C:", ts["lr_cv_by_C"])
    print(f"RF:     {ts['rf_combinations']} combos ({ts['rf_total_fits']} fits) | "
          f"best={ts['rf_best_params']} | CV F1={ts['rf_best_cv_f1']:.3f} (std={ts['rf_best_cv_std']:.3f})")

    print("\n--- 6. VALIDATION THRESHOLD SELECTION & FINAL TEST EVALUATION ---")
    vt = res["validation_thresholds"]
    print(f"LogReg val optimal threshold={vt['lr_threshold']:.2f}, val_cost=INR {vt['lr_val_best']['cost_inr']:,}")
    print(f"RF     val optimal threshold={vt['rf_threshold']:.2f}, val_cost=INR {vt['rf_val_best']['cost_inr']:,}")
    te = res["test_evaluation"]
    print(f"Selected model (by validation cost): {te['selected_model']} (threshold={te['selected_threshold']:.2f})")
    print("Test LogReg:", te["lr_test"])
    print("Test RF:    ", te["rf_test"])
    print(f"Policy costs -> No Action: INR {te['no_action_cost']:,} | Offer Everybody: INR {te['offer_all_cost']:,}")

    print("\n--- 7. FEATURE IMPORTANCES, COEFFICIENTS & PERSISTENCE ---")
    print("RF Top 5 Features:")
    print(res["rf_top5_features"].to_string(index=False))
    coefs = res["lr_coefficients"]
    key_feats = ["support_calls_90d", "tenure_months", "n_failed_6m"]
    print("\nSelected Logistic Regression Coefficients:")
    print(coefs[coefs["feature"].isin(key_feats)].to_string(index=False))
    print("\nPersistence check:", res["persistence"])


if __name__ == "__main__":
    main()
