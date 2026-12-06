"""
run_all.py -- End-to-End Pipeline Runner (Parts A, B, C, and D).

Runs every stage of the Tata Play Subscriber Retention & Support Copilot
in strict dependency order:
    Part A -> Clean CSVs & SQLite database (data/tataplay.db)
    Part B -> Churn model (outputs/churn_model.joblib) & test scores (outputs/test_scores.csv)
    Part C -> Segments (outputs/segments.csv) & priority list (outputs/retention_priority.csv)
    Part D -> Classification, Extraction, RAG eval, & Retention Briefs
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts.run_part_a import main as run_part_a
from scripts.run_part_b import main as run_part_b
from scripts.run_part_c import main as run_part_c
from scripts.run_part_d import main as run_part_d


def main():
    """Execute Parts A through D sequentially."""
    run_part_a()
    print("\n")
    run_part_b()
    print("\n")
    run_part_c()
    print("\n")
    run_part_d()
    print("\nALL PARTS (A, B, C, D) COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
