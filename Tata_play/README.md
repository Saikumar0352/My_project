# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end data engineering, machine learning, segmentation, and AI support workflow built on synthetic subscriber, recharge, plan, ticket, and policy data (all monetary values are in INR).

### Architecture & Tech Stack
- **Language & Core Stack**: Python `3.11.1`, `pandas 3.1.1`, `numpy 2.4.6`, `scikit-learn 1.9.1`, `joblib 1.6.0`, `pydantic 2.14.4`, `langchain-core 1.8.4`, `chromadb 1.5.9` (with built-in `ONNXMiniLM_L6_V2` running `all-MiniLM-L6-v2` without PyTorch), `requests 2.34.2`, and `sqlite3`.
- **Part A (Data Foundation)**: Audits raw CSV exports, cleans `subscribers.csv` and `recharges.csv` without pre-split imputation, stores clean tables in SQLite (`data/tataplay.db`), and runs analytical SQL queries (`sql/queries.sql`).
- **Part B (Churn Prediction)**: Builds 16 snapshot-safe features as of `2026-03-31`, prevents data leakage, tunes Logistic Regression and Random Forest via 5-fold `StratifiedKFold` `GridSearchCV`, optimizes the decision threshold on validation error costs, and saves `outputs/churn_model.joblib` and `outputs/test_scores.csv`.
- **Part C (Segmentation & Revenue at Risk)**: Clusters subscribers with K-means (`K=4`), models next-cycle spend under collinearity using Linear, Ridge, and Lasso regression, and ranks the top-15 test subscribers by expected revenue at risk (`outputs/retention_priority.csv`).
- **Part D (Support Copilot)**: Wraps `mock_llm.py` (or a live OpenRouter-compatible endpoint via `LLM_MODE=live`) with exponential-backoff retries, compares zero-shot vs few-shot LangChain ticket classification, validates extracted JSON tickets with Pydantic v2 retries, evaluates ChromaDB policy RAG with chunk-size comparison, and generates validated retention briefs (`outputs/retention_briefs.jsonl`).

### Repository Structure
```text
Tata_play/
|-- generate_data.py              # Unmodified supplied synthetic data generator
|-- mock_llm.py                   # Unmodified supplied offline chat-completion mock
|-- requirements.txt              # Pinned Python 3.11 environment packages
|-- .gitignore                    # Excludes .venv/, __pycache__/, and .env
|-- README.md                     # Complete documentation and checkpoints
|-- data/
|   |-- raw/                      # Generated raw CSVs
|   |-- clean/                    # Cleaned CSVs (subscribers, recharges, plans)
|   |-- policies/                 # 5 policy text files
|   |-- tataplay.db               # SQLite database
|-- sql/
|   |-- queries.sql               # Part A SQL queries Q1-Q4
|-- src/
|   |-- __init__.py
|   |-- data_cleaning.py          # Part A auditing & cleaning
|   |-- database.py               # Part A SQLite load & SQL runner
|   |-- features.py               # Shared Part B/D feature engineering
|   |-- churn_prediction.py       # Part B ML training, tuning & threshold selection
|   |-- segmentation.py           # Part C K-means clustering & profiling
|   |-- spend_prediction.py       # Part C collinearity, Ridge/Lasso & stability
|   |-- revenue_at_risk.py        # Part C top-15 revenue-at-risk priority list
|   |-- llm_client.py             # Part D Task 1 reliable LLM HTTP client
|   |-- ticket_classification.py  # Part D Task 2 LangChain prompt classification
|   |-- ticket_extraction.py      # Part D Task 3 Pydantic extraction + retry
|   |-- policy_rag.py             # Part D Task 4 ChromaDB RAG + evaluation
|   |-- copilot.py                # Part D Task 5 end-to-end retention briefs
|-- scripts/
|   |-- run_part_a.py
|   |-- run_part_b.py
|   |-- run_part_c.py
|   |-- run_part_d.py
|   |-- run_all.py                # Runs Parts A -> B -> C -> D sequentially
|-- outputs/
    |-- churn_model.joblib
    |-- test_scores.csv
    |-- segments.csv
    |-- retention_priority.csv
    |-- ticket_classification.csv
    |-- ticket_extractions.jsonl
    |-- rag_eval.csv
    |-- retention_briefs.jsonl
```

---

## Reproduce

Run the following numbered commands from the repository root using Python 3.11 (tested on Windows PowerShell with Python `3.11.1`; on macOS/Linux activate with `source .venv/bin/activate` and replace `.\.venv\Scripts\python.exe` with `python`):

1. Create and activate a Python 3.11 virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install exact pinned dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Generate all raw datasets and policy documents (verify the last output line matches `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`):
   ```powershell
   python generate_data.py
   ```
4. Run Part A (Audit, Clean, SQLite Database, SQL Queries Q1–Q4):
   ```powershell
   python scripts/run_part_a.py
   ```
5. Run Part B (Feature Engineering, Leakage Check, Tuning, Cost Thresholding, Model Persistence):
   ```powershell
   python scripts/run_part_b.py
   ```
6. Run Part C (K-Means Segmentation, Spend Regression, Revenue at Risk):
   ```powershell
   python scripts/run_part_c.py
   ```
7. Run Part D (LLM Client Demos, Classification, Extraction, Policy RAG, Retention Briefs; downloads the ~79 MB `all-MiniLM-L6-v2` ONNX cache once on first run):
   ```powershell
   python scripts/run_part_d.py
   ```
8. Optional single-command run of all four parts:
   ```powershell
   python scripts/run_all.py
   ```

> **Optional Live LLM Endpoint Mode**: By default, `src/llm_client.py` runs completely offline against `mock_llm.py`. To point the same client at a live OpenRouter-compatible endpoint without changing code, set environment variables `LLM_MODE=live` and `OPENROUTER_API_KEY=<your_key>` (stored in an uncommitted `.env` file or shell environment; never commit API keys).

---

## Part A

### 1. Raw Data Audit
- `data/raw/subscribers.csv`: shape `(2415, 17)`
- `data/raw/recharges.csv`: shape `(13055, 6)`
- `data/raw/plans.csv`: shape `(6, 5)`

| Table | Column | Dtype | Missing Count | Missing % |
|---|---|---|---:|---:|
| `subscribers.csv` | `subscriber_id` | `str` | 0 | 0.00% |
| `subscribers.csv` | `city` | `str` | 0 | 0.00% |
| `subscribers.csv` | `plan_id` | `str` | 0 | 0.00% |
| `subscribers.csv` | `tenure_months` | `int64` | 0 | 0.00% |
| `subscribers.csv` | `age` | `float64` | 99 | 4.10% |
| `subscribers.csv` | `payment_mode` | `str` | 116 | 4.80% |
| `subscribers.csv` | `auto_renew` | `str` | 0 | 0.00% |
| `subscribers.csv` | `add_on_count` | `int64` | 0 | 0.00% |
| `subscribers.csv` | `monthly_recharge_inr` | `int64` | 0 | 0.00% |
| `subscribers.csv` | `hours_watched_per_week` | `float64` | 0 | 0.00% |
| `subscribers.csv` | `hd_hours_per_week` | `float64` | 0 | 0.00% |
| `subscribers.csv` | `sports_hours_per_week` | `float64` | 0 | 0.00% |
| `subscribers.csv` | `channels_watched` | `int64` | 0 | 0.00% |
| `subscribers.csv` | `support_calls_90d` | `int64` | 0 | 0.00% |
| `subscribers.csv` | `closure_request_logged` | `str` | 0 | 0.00% |
| `subscribers.csv` | `next_cycle_recharge_inr` | `float64` | 516 | 21.37% |
| `subscribers.csv` | `churned` | `int64` | 0 | 0.00% |
| `recharges.csv` | `recharge_id` | `str` | 0 | 0.00% |
| `recharges.csv` | `subscriber_id` | `str` | 0 | 0.00% |
| `recharges.csv` | `recharge_date` | `str` | 0 | 0.00% |
| `recharges.csv` | `amount_inr` | `str` | 0 | 0.00% |
| `recharges.csv` | `status` | `str` | 0 | 0.00% |
| `recharges.csv` | `channel` | `str` | 0 | 0.00% |

**Audit Checkpoints**:
- `subscribers.csv`: `2,415` rows, `15` exact duplicate rows, `2,400` distinct `subscriber_id`, `99` blank `age`, `6` `age` values outside 10–100, `116` blank `payment_mode`, `22` distinct raw `city` spellings, `6` distinct raw `auto_renew` spellings, `516` blank `next_cycle_recharge_inr`.
- `recharges.csv`: `13,055` rows, `60` exact duplicate rows, `12,995` distinct `recharge_id`, `366` `amount_inr` values that are not plain numbers, `6` distinct raw `status` spellings, `10` rows whose `subscriber_id` does not exist in `subscribers.csv`.

### 2. Cleaning Rules & Results
No missing value was imputed in Part A. Imputing `age` or `payment_mode` before the Part B train/validation/test split would leak statistics (like median age or most-frequent payment mode) from validation and test rows into the training pipeline.

- **`subscribers.csv` cleaning rules**:
  1. Dropped exact duplicate rows: removed `15` rows (`2,400` remain).
  2. Standardized `city` (trimmed whitespace, lowercased, mapped `Bangalore->Bengaluru`, `Bombay->Mumbai`, `Madras->Chennai`, `Calcutta->Kolkata`, `New Delhi->Delhi`, `Hyd->Hyderabad`): modified `892` values. City counts: `Mumbai` 524, `Delhi` 436, `Chennai` 391, `Bengaluru` 386, `Hyderabad` 262, `Pune` 245, `Kolkata` 156.
  3. Standardized `auto_renew` (`y/yes->Yes`, `n/no->No`): modified `695` values. Final counts: `No` 1,355 / `Yes` 1,045.
  4. Converted impossible `age` values (`< 10` or `> 100`) to `NaN`: modified `6` values. Remaining missing values: `104` missing `age` and `114` missing `payment_mode`.
  5. Target class balance: `514` churned subscribers (`21.42%`).
- **`recharges.csv` cleaning rules**:
  1. Dropped exact duplicate rows: removed `60` rows.
  2. Removed orphan rows whose `subscriber_id` is absent from `subscribers`: removed `10` rows (`12,985` remain).
  3. Lowercased and trimmed `status`: standardized `5,099` values. Final counts: `success` 11,442, `failed` 1,422, `pending` 121.
  4. Converted `amount_inr` to numeric and rebuilt non-numeric strings (e.g., `"INR 498"`) from each subscriber's `monthly_recharge_inr`: rebuilt `364` amounts. Total successful recharge amount: `INR 6,457,573`.
  5. Parsed `recharge_date` as ISO date strings (`YYYY-MM-DD`): `12,985` dates parsed.
- **`plans.csv`**: copied unchanged (`6` rows) to `data/clean/plans.csv`.

### 3. SQLite Queries (`data/tataplay.db` & `sql/queries.sql`)

**Q1 — Revenue by Plan (successful recharges only, confirmed identically via `pandas` `groupby`)**:

| Plan Name | Total Revenue (INR) | Avg Recharge (INR) | Distinct Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Q2 — Subscribers who never successfully recharged**:
- `76` subscribers total, of whom `68` have `tenure_months = 0`.
- An `INNER JOIN` only keeps rows where a subscriber matches at least one row in the `recharges` table with `status = 'success'`. Consequently, all `76` subscribers with zero successful recharges would be dropped silently from the result instead of appearing with `NULL` recharge columns.

**Q3 — Ranking within each city (`RANK()`, `DENSE_RANK()`, `ROW_NUMBER()`)**:
- Subscribers with `RANK() = 1`: `Bengaluru` 10, `Chennai` 10, `Delhi` 5, `Hyderabad` 5, `Kolkata` 2, `Mumbai` 6, `Pune` 4 (while `ROW_NUMBER() = 1` is always `1` per city).
- Kolkata first 4 rows:

| City | Subscriber ID | Total Successful (INR) | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |
|---|---|---:|---:|---:|---:|
| Kolkata | TP00074 | 6,876 | 1 | 1 | 1 |
| Kolkata | TP00917 | 6,876 | 1 | 1 | 2 |
| Kolkata | TP00143 | 6,582 | 3 | 2 | 3 |
| Kolkata | TP01355 | 6,582 | 3 | 2 | 4 |

- To list "the top spender per city" (`= 1`), use `RANK()` (or `DENSE_RANK()`), because `ROW_NUMBER()` breaks ties arbitrarily by `subscriber_id` and hides tied co-leaders like `TP00917` in Kolkata (and for `RANK() <= N` vs `DENSE_RANK() <= N`, `RANK()` preserves exact headcount positions whereas `ROW_NUMBER()` forces arbitrary ordering on ties).

**Q4 — Running recharge total for `TP00010`**:
- `5` successful recharge rows (`R000053`, `R000055`, `R000056`, `R000057`, `R000058`), each `INR 498`, with the running total ending at `INR 2,490`.

---

## Part B

### 1. Problem Framing & Class Balance
- Class balance: `514` churned out of `2,400` subscribers (`21.42%`).

| Framing Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether to proactively send a retention intervention to a subscriber before the April 2026 billing cycle. |
| Who acts and what do they do differently? | The Retention Desk prioritizes high-risk subscribers for policy-approved offers (discount, free add-on, or auto-renew setup call) instead of taking no action or spamming everyone. |
| Exact target column | `churned` (`1` = cancelled in April 2026, `0` = stayed). |
| Target type | Binary category (`0` / `1`). |
| What wrong predictions cost | False Negative (missed churner): `INR 1,200` lost revenue. False Positive (unnecessary offer): `INR 300` retention deal cost. |

### 2. Features, Three-Way Split & Leakage Proof
- Built `12` numeric features (`tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`) and `4` categorical features (`city`, `plan_id`, `payment_mode`, `auto_renew`) as of `2026-03-31`. `recency_days` is missing for `76` subscribers (matching Q2).
- Three-way stratified split (`random_state=42`):
  - **Train**: `1,440` rows (`308` churners) — used to fit imputers, scalers, encoders, models, and 5-fold cross-validation.
  - **Validation**: `480` rows (`103` churners) — used to compare models and choose the cost-optimal probability threshold.
  - **Test**: `480` rows (`103` churners) — locked away during all fitting, tuning, and threshold selection, and evaluated **only once** at the end to give an unbiased estimate of real-world performance.
- **No imputer, scaler, encoder, or threshold search saw test rows**. Execution order: `Train (fit + CV)` -> `Validation (leakage check, overfitting check, threshold search, model selection)` -> `Test (one-time final evaluation)`.
- **Data Leakage Experiment** (columns `closure_request_logged` and `next_cycle_recharge_inr`, which are only known during/after the churn label window):
  - With leakage (`RandomForestClassifier`, validation set): Accuracy = `0.983`, Churn F1 = `0.961`.
  - Without leakage (`RandomForestClassifier`, validation set): Accuracy = `0.823`, Churn F1 = `0.514`.
  - Why it cannot be shipped: In production on `2026-03-31`, neither April's `next_cycle_recharge_inr` nor a future `closure_request_logged` exists yet for active subscribers. A model relying on them achieves illusory 98% accuracy by reading the future outcome rather than predicting churn early enough to intervene.

### 3. Preprocessing, Baselines & Overfitting Sweep
- `ColumnTransformer` fitted on training rows only produces `31` output columns with `0` remaining `NaN` values in train and validation.
- Learned training median `age`: `38.0`.
- Learned training scaler mean `tenure_months`: `22.65` vs full-dataset mean `22.46`. They differ because the `1,440`-row training subset is a random 60% sample whose sample mean naturally varies slightly from the full 2,400-row mean; fitting only on training prevents validation/test distributions from influencing scaling.

| Model / Experiment | Train Accuracy | Val Accuracy | Val Precision | Val Recall | Val Churn F1 |
|---|---:|---:|---:|---:|---:|
| Majority-Class Baseline (always `0`) | — | 0.785 | 0.000 | 0.000 | 0.000 |
| Default `LogisticRegression(max_iter=1000)` | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted `DecisionTreeClassifier` | 1.000 | — | — | — | 0.459 |
| Default `RandomForestClassifier(n_estimators=100)` | 1.000 | — | — | — | 0.514 |

**Decision Tree Depth Sweep (`max_depth` = 1 to 10)**:

| `max_depth` | Train Accuracy | Val Churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | **0.545** |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The widening gap between rising training accuracy (`0.815 -> 0.957`) and falling validation F1 after depth `6` (`0.545 -> 0.440`) shows classic overfitting. A greedy tree keeps splitting on tiny sample quirks and noise in the training data until leaves memorize individual subscribers that do not generalize to unseen validation rows.

### 4. Cross-Validation Tuning, Threshold Selection & Test Evaluation
- **5-fold `StratifiedKFold(shuffle=True, random_state=42)` `GridSearchCV(scoring="f1")` on Training (1,440 rows)**:
  - **Logistic Regression** (`5` combinations, `25` fits): best `C=100` with CV F1 = `0.507` (`std = 0.035`; all `C >= 0.1` scored within `0.008` of the best).
  - **Random Forest** (`45` combinations, `225` fits): best `max_depth=8, max_features=5, n_estimators=100` with CV F1 = `0.439` (`std = 0.061`).
  - **Fold Consistency**: Logistic Regression (`std = 0.035`) is more consistent across folds than Random Forest (`std = 0.061`). Lower variance across folds matters because it gives higher confidence that the model's performance will hold steady on new monthly cohorts rather than swinging by luck of the sample.

- **Validation Cost-Optimal Thresholds & One-Time Test Results**:

| Model | Val Optimal Threshold | Val Cost (INR) | Test TN / FP / FN / TP | Test Precision | Test Recall | Test F1 | Test Cost (INR) |
|---|---:|---:|---|---:|---:|---:|---:|
| Tuned Random Forest (`selected`) | **0.30** | **53,100** | 310 / 67 / 29 / 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Tuned Logistic Regression | 0.20 | 56,400 | 275 / 102 / 17 / 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| Policy: No Action | — | — | 377 / 0 / 103 / 0 | — | 0.000 | 0.000 | 123,600 |
| Policy: Offer Everybody | — | — | 0 / 377 / 0 / 103 | 0.215 | 1.000 | 0.353 | 113,100 |

- **Model Selection Justification**: Following the leakage-free protocol, **Random Forest** (threshold `0.30`) was selected because it achieved the lower validation cost (`INR 53,100` vs `INR 56,400`), even though Logistic Regression happened to score slightly lower on the locked test set (`INR 51,000`). On the test set, the selected Random Forest reduces retention cost to `44.4%` of the No-Action baseline (`INR 54,900 <= INR 74,160` 60% bar), reaches `0.718` recall (`>= 0.55` bar), and achieves `0.607` F1 (`>= 0.50` bar). While Logistic Regression offers simpler linear coefficients for stakeholders, Random Forest captures non-linear interactions (such as high support calls combined with disabled auto-renew) and gives strong precision (`0.525`) with far fewer unnecessary retention offers (`67` vs `102` false positives).

### 5. Feature Explanations & Model Persistence
- **Top 5 Random Forest `feature_importances_`**:
  1. `support_calls_90d` (`0.196`) — Frequent recent support calls are the single strongest signal of frustration and imminent churn.
  2. `recency_days` (`0.091`) — Longer gaps since the last successful payment signal lapsing engagement.
  3. `tenure_months` (`0.082`) — Newer subscribers churn at much higher rates than established households.
  4. `n_success_6m` (`0.079`) — Fewer completed recharge cycles correlate with low stickiness or short tenure.
  5. `hd_hours_per_week` (`0.067`) — Higher weekly HD viewing indicates deeper engagement and lower likelihood of leaving.
- **Selected Logistic Regression Coefficient Signs**:
  - `support_calls_90d`: `+1.075` (positive) — More support calls sharply increase predicted churn risk.
  - `tenure_months`: `-0.511` (negative) — Longer tenure steadily reduces churn risk.
  - `n_failed_6m`: `+0.211` (positive) — Repeated payment failures push subscribers toward leaving.
- **Persistence & Parity**: Saved selected pipeline to `outputs/churn_model.joblib`, reloaded it, verified `0.0` maximum probability difference across all `480` test rows, and wrote `outputs/test_scores.csv` (`480` rows).

---

## Part C

### 1. K-Means Clustering (`K = 2..8`)

| `K` | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3,728.22 | 0.420 |
| 3 | 2,812.96 | 0.346 |
| **4** | **2,193.93** | **0.340** |
| 5 | 1,781.09 | 0.343 |
| 6 | 1,502.48 | 0.344 |
| 7 | 1,292.83 | 0.364 |
| 8 | 1,191.42 | 0.336 |

- Why `K=8` always has lower inertia than `K=2`: Adding more centroids strictly shrinks the distance from each point to its nearest centroid (in the extreme `K = N`, inertia becomes `0`). Why `K=2` has the best silhouette here: With only 2 clusters, high-engagement/high-spend viewers cleanly separate from low-usage subscribers with wide inter-cluster gaps. Why neither alone picks `K`: Relying on minimum inertia picks `K=8` (fragmented clusters), while `K=2` merges newly joined high-churn subscribers with established budget users; `K=4` sits near the elbow where inertia drops sharply (`3728 -> 2813 -> 2194`) and yields four clear, actionable business personas.

### 2. Segment Profiling (`K = 4`) & Manual Assignment
*Note: `segment_id` integers (`0`–`3`) are arbitrary cluster labels with no natural numerical order.*

| `segment_id` | Business Name | Size | Mean Tenure (mo) | Mean Weekly Hours | Mean Monthly Recharge (INR) | Churn Rate | Recommended Action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Budget Steady | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Keep pricing predictable and encourage low-friction UPI auto-renew. |
| 1 | Loyal Family | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Cross-sell relevant regional or HD add-on packs and reward annual commitment. |
| 2 | **Premium** | 480 | 34.20 | 33.64 | 942.32 | 10.63% | Protect with priority 24h tech support, loyalty perks, and VIP renewal reminders. |
| 3 | **At-Risk** | 784 | 6.32 | 14.85 | 513.51 | 32.78% | Target early with onboarding check-ins, auto-renew setup nudges, and retention offers. |

- **Manual New-Subscriber Assignment** (`tenure_months=4`, `hours_watched_per_week=15`, `monthly_recharge_inr=520`):
  - Standardized vector: `(-1.2063, -0.3226, -0.1429)`.
  - Scaled Euclidean distances to centroids: `At-Risk` (`id=3`): **`0.1529`**, `Budget Steady` (`id=0`): `1.7083`, `Loyal Family` (`id=1`): `2.0937`, `Premium` (`id=2`): `3.1170`.
  - Nearest centroid is `At-Risk` (`3`), which agrees identically with `kmeans.predict()`. Saved `2,400` rows to `outputs/segments.csv`.

### 3. Collinearity, Spend Prediction & Stability
- **Viewing-Feature Correlation Pairs (`|r| > 0.9`)**:
  - `hours_watched_per_week` <-> `hd_hours_per_week`: `0.979`
  - `hours_watched_per_week` <-> `sports_hours_per_week`: `0.947`
  - `hours_watched_per_week` <-> `channels_watched`: `0.938`
  - `hd_hours_per_week` <-> `sports_hours_per_week`: `0.927`
  - `hd_hours_per_week` <-> `channels_watched`: `0.921`
  - (`sports_hours_per_week` <-> `channels_watched` is `0.891`, below `0.9`.)

- **Spend Prediction Models** (`churned == 0`; `1,508` train / `378` test rows):

| Model | Best `alpha` | 5-Fold CV $R^2$ | Test $R^2$ | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| `LinearRegression` | — | 0.9941 | 0.9930 | 20.16 | 24.70 |
| `Ridge` | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| `Lasso(max_iter=10000)` | 0.10 | 0.9941 | 0.9930 | 20.11 | 24.65 |

- **Lasso Zeroed Features**: `tenure_months`, `hours_watched_per_week`, `channels_watched`. Because `hours_watched_per_week` and `channels_watched` move almost linearly with `hd_hours_per_week` and `sports_hours_per_week` (`r > 0.92`), Lasso's L1 penalty drops the redundant variables to exact zero while keeping the remaining features that capture the signal without hurting $R^2$.
- **Coefficient Stability Experiment** (`hours_watched_per_week` standardized coefficient across five 80% subsamples):
  - `LinearRegression`: `[-5.7315, -1.7122, -4.8386, -7.7364, -4.7335]` -> population `std (ddof=0) = 1.945` (`ddof=1`: `2.175`).
  - `Ridge(alpha=30)`: `[13.2598, 15.5537, 13.5812, 13.0237, 13.7861]` -> population `std (ddof=0) = 0.896` (`ddof=1`: `1.001`).
  - Interpretation: Under strong collinearity, individual linear-regression coefficients (even flipping sign to negative here!) are unstable and cannot be interpreted literally as independent feature effects, whereas Ridge spreads weight evenly and cuts coefficient variance by more than half.

### 4. Revenue at Risk (`outputs/retention_priority.csv`)
- Top 15 test subscribers ranked by `revenue_at_risk_inr = churn_probability * predicted_next_recharge_inr` (using the tuned Ridge pipeline):
  - Total revenue at risk across the top 15: **`INR 8,716.53`**.
  - Actual churners in top 15: **`12 / 15`** (`80%`, nearly 4x the `21.4%` base rate and well above the `>= 9` bar).
- *Note*: This priority list is built from test-set subscribers whose April 2026 churn outcome is already known, so it serves to illustrate the ranking method rather than representing a forward-looking live evaluation.

---

## Part D

### 1. Reliable LLM Client (`src/llm_client.py`)
1. **401 & 404 without retries**: Missing `Authorization` header raises `LLM API error HTTP 401`; wrong URL raises `LLM API error HTTP 404` immediately without retrying.
2. **Token truncation (`max_tokens=3`)**: Returns truncated `"I am"` with `finish_reason="length"` and logs a warning.
3. **Stateless API memory check**: Sending `[{"role": "user", "content": "What is my name?"}]` returns `"I do not know your name."`; sending `"My name is Asha."` + assistant reply + `"What is my name?"` returns `"Your name is Asha."`.
4. **30-call loop rate-limit recovery**: `30` sequential requests trigger `3` HTTP `429` responses (every 9th HTTP call) that succeed after exponential backoff (`0.05s`), completing in `33` total `post()` calls (`3` recovered).

### 2. Prompt Design & Ticket Classification (`outputs/ticket_classification.csv`)

| Prompt | Readable Tickets | Valid Labels | Correct | Accuracy | Recovered 429s |
|---|---:|---:|---:|---:|---:|
| Weak (`Classify the ticket.`) | 146 | 0 | 0 | 0.00% | 18 |
| Strong Zero-Shot | 146 | 146 | 123 | 84.25% | 18 |
| Few-Shot (13 examples) | 146 | 146 | 142 | 97.26% | 18 |

- **4 Tickets Misclassified by Few-Shot**:
  - `T0041` (true: `plan_change`, pred: `billing`): *"Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan."*
  - `T0094` (true: `cancellation`, pred: `signal`): *"I want to cancel my subscription because the picture keeps freezing."*
  - `T0110` (true: `signal`, pred: `cancellation`): *"Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night."*
  - `T0136` (true: `signal`, pred: `cancellation`): *"Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help."*
- **Common pattern & fix**: All four tickets mention **two intents** (either negated intent like *"do not want to cancel"* or secondary context like *"last recharge went through fine"*), fooling keyword-heavy matching. In production, adding contrastive negative/multi-intent few-shot examples (showing negation and primary-vs-background intent) and instructing the model to identify the *requested action* before outputting the label would resolve these edge cases.
- **Chain-of-Thought (CoT) tradeoff**: CoT prompting is worth its extra output tokens on multi-step reasoning tasks (such as math, complex policy conflict resolution, or subtle multi-intent disambiguation). It is unnecessary for routine single-intent ticket routing where 97.26% accuracy is already achieved with a single label token, keeping latency and token cost minimal.

### 3. Pydantic-Validated Extraction (`outputs/ticket_extractions.jsonl`)
- **3 Hand-Made Validation Checks**:
  1. `urgency="3"` -> coerced cleanly to `3` (`int`).
  2. `urgency=9` -> `ValidationError` on field `('urgency',)` (`less_than_equal`).
  3. `category="refund"` -> `ValidationError` on field `('category',)` (`literal_error`).
- **150-Ticket Extraction Run**:
  - Valid on 1st attempt: `118`
  - Valid after 1 retry (`VALIDATION ERROR:` feedback): `28`
  - `manual_review` after 2 failed retries: `4` (the four `"..."` unreadable tickets)
  - Total 1st-attempt failures: `32` -> `16` invalid JSON/non-JSON (`12` wrapped in chatty prose + `4` unreadable `"..."`) and `16` valid JSON breaking Pydantic constraints (`6` with `urgency=7` + `10` invalid `category`).
  - Rate limits recovered: `23` (`209` total HTTP calls).
  - Among the `146` valid records: `31` have `wants_refund=True` and `75` have `subscriber_id=None`.
  - **Production handling of `manual_review`**: Tickets routed to `manual_review` enter a human support queue with their raw text and validation error logs attached, ensuring automated pipelines never drop or silently corrupt unreadable customer complaints.

### 4. Policy RAG Assistant & Chunk-Size Comparison (`outputs/rag_eval.csv`)
- **Embedding model used**: ChromaDB's built-in `ONNXMiniLM_L6_V2()` (`all-MiniLM-L6-v2` quantized ONNX runtime, cosine space `hnsw:space="cosine"`).
- **Primary configuration (`size=400, overlap=60`)**: `13` total chunks (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2).
- **Retrieval Evaluation (16 questions)**:
  - Answerable (`12` questions): Top-3 file hits = `12 / 12`, Top-1 file hits = `12 / 12`.
  - Answerable top-1 similarity range: `0.334` to `0.637` (mean `0.514`).
  - Unanswerable top-1 similarities (`4` questions): `0.069`, `-0.047`, `0.295`, `0.304`.
  - Keyword overlap baseline (`mock_llm.STOP` removed): `9 / 12` top-1 file hits.
  - **Why semantic search beats keywords & closest unanswerable query**: Semantic embeddings match meaning across paraphrases (e.g., *"top-up money"* -> *"recharge amount"*, *"cheaper pack"* -> *"downgrade"*), whereas exact keyword overlap misses synonyms (`9/12`). The closest unanswerable question is *"Is international roaming available on the mobile app?"* (`0.304`), because *"mobile app"* / *"app"* overlaps semantically with Tata Play's app support and closure clauses.
- **Rejection Threshold & Grounding**:
  - Calibrated threshold: `0.319` (midpoint between `0.304` highest unanswerable and `0.334` lowest answerable). **Margin note**: the separation window is thin (`0.030` wide), so a slightly different phrasing or embedding build could push a borderline question across the threshold.
  - Grounded prompt: `12 / 12` answerable questions contain the exact expected fact, and `4 / 4` unanswerable questions return `"I don't have enough information to answer that."` without calling the LLM.
  - Ungrounded prompt: Every question receives the same confident hallucinated response: `"As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."`
- **Chunk-Size Comparison (`size=200, overlap=30` vs `400/60`)**:
  - `200/30`: `25` chunks; expected fact present in top-3 chunks for `11 / 12` questions; grounded answers contain expected fact for `8 / 12` questions (down from `12 / 12` with `400/60`).
  - **Why smaller chunks lost information**: Splitting sentences across 200-character boundaries separates conditions from their numbers or remedies (e.g., separating *"within 2 hours"* or *"twice, 24 hours apart"* from the rule subject), so either the matching fragment misses the key fact or the chunk no longer scores high enough to be retrieved together.

### 5. Retention Copilot (`outputs/retention_briefs.jsonl`)
- Processed all `15` subscribers from `outputs/retention_priority.csv`: `15 / 15` valid, Pydantic-verified, consistent with `subscriber_id` and `risk_band`, and matching `outputs/churn_model.joblib` probabilities to within `< 1e-4`.
- **Counts by `risk_band`**: `High` = `14`, `Medium` = `1` (`TP01548` at `0.3662`), `Low` = `0`. *(Note: `TP01015` has probability `0.4021 >= 0.40` and sits right above the High threshold.)*
- **Counts by `recommended_action`**:
  - `"Offer a free add-on pack for 2 months."`: `6`
  - `"Offer an auto-renew setup call and a 7 day grace extension."`: `4`
  - `"Offer a loyalty discount of 15 percent on the next three recharges."`: `4`
  - `"No retention offer applies; keep monitoring the account."`: `1`
- **Policy source**: `retention_offers_policy.txt` for all `15 / 15` briefs.
- **Policy Rule Verification Table**:

| Condition | Policy Rule | Observed Subscribers | Briefs Matching Rule |
|---|---|---:|---:|
| `High` & `failed_recharges_6m >= 3` | Auto-renew setup call + 7 day grace extension | 4 (`TP00798`, `TP02346`, `TP00188`, `TP02113`) | 4 / 4 |
| `High` & `< 3` failed & `tenure_months >= 12` | 15% loyalty discount on next 3 recharges | 4 (`TP02228`, `TP00923`, `TP02317`, `TP01015`) | 4 / 4 |
| `High` & `< 3` failed & `tenure_months < 12` | Free add-on pack for 2 months | 6 (`TP00986`, `TP00453`, `TP00061`, `TP01620`, `TP00834`, `TP00447`) | 6 / 6 |
| `Medium` or `Low` | No retention offer applies | 1 (`TP01548`) | 1 / 1 |

---

## Limitations and Next Steps

1. **Synthetic Data Distribution**: All tables, viewing correlations, and churn formulas come from a deterministic synthetic generator (`generate_data.py`). Before production deployment, models and cost ratios (`INR 1,200` vs `INR 300`) must be recalibrated on real Tata Play billing and churn logs.
2. **Single Historical Snapshot**: Features cover a single 6-month window ending `2026-03-31` and predict one month (`April 2026`). Multi-month rolling backtests (out-of-time validation across seasonal billing periods like IPL/festive months) are needed to verify temporal stability.
3. **Deterministic Offline LLM Mock**: Language tasks used `mock_llm.py` for offline reproducibility. Switching `LLM_MODE=live` with a hosted model will introduce real-world prompt sensitivity, latency, and JSON formatting edge cases that require monitoring and prompt evaluation on real tickets.
4. **Retrospective Priority List**: `outputs/retention_priority.csv` ranks subscribers from the held-out test set whose churn outcome is already known, serving as an illustrative demonstration rather than an active forward-looking retention campaign.
5. **Thin RAG Rejection Margin**: The similarity gap between the lowest answerable policy question (`0.334`) and highest unanswerable question (`0.304`) is only `0.030`. Next steps include adding a cross-encoder re-ranker or richer domain policy metadata to widen separation before rejecting queries.
