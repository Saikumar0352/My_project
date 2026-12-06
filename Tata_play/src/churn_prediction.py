"""
churn_prediction.py -- Part B: Trustworthy Churn Prediction Pipeline.

What this module does:
1. Builds the 16-feature modeling table (12 numeric + 4 categorical).
2. Splits data into Train (1,440) / Validation (480) / Test (480) using stratified splits.
3. Demonstrates why data leakage columns (closure_request_logged, next_cycle_recharge_inr)
   produce fake high accuracy and excludes them from all real models.
4. Fits preprocessing (SimpleImputer, StandardScaler, OneHotEncoder) on Train ONLY.
5. Compares baseline, Logistic Regression, Decision Tree (with depth sweep 1..10),
   and Random Forest models.
6. Tunes Logistic Regression and Random Forest using 5-fold StratifiedKFold GridSearchCV.
7. Selects the cost-optimal alert threshold on Validation (FN=INR 1200, FP=INR 300).
8. Evaluates once on Test, explains top features, saves outputs/churn_model.joblib,
   verifies reload parity, and writes outputs/test_scores.csv.
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_feature_table,
)



COST_MISSED_CHURN = 1200  
COST_UNNECESSARY_OFFER = 300  


def build_preprocessor(numeric_cols=None, categorical_cols=None):
    """
    Create the ColumnTransformer that imputes, scales, and encodes features.

    Why ColumnTransformer + Pipeline:
    Wrapping preprocessing inside a scikit-learn Pipeline ensures that medians,
    means, standard deviations, and categories are learned ONLY from the training
    fold during cross-validation and training—never from validation or test rows.

    Input:
        numeric_cols (list[str] | None): Numeric feature names.
        categorical_cols (list[str] | None): Categorical feature names.

    Output:
        ColumnTransformer: Unfitted scikit-learn preprocessing transformer.
    """
    num_cols = numeric_cols if numeric_cols is not None else NUMERIC_FEATURES
    cat_cols = categorical_cols if categorical_cols is not None else CATEGORICAL_FEATURES

 
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )


    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        verbose_feature_names_out=False,
    )


def evaluate_predictions(y_true, y_pred):
    """
    Compute classification metrics and business retention cost for binary predictions.

    Input:
        y_true (array-like): True churn labels (0 or 1).
        y_pred (array-like): Predicted churn labels (0 or 1).

    Output:
        dict: TN, FP, FN, TP counts, accuracy, precision, recall, F1, and total INR cost.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = int(COST_MISSED_CHURN * fn + COST_UNNECESSARY_OFFER * fp)

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "cost_inr": total_cost,
    }


def find_optimal_threshold(y_val, val_probs):
    """
    Search thresholds from 0.10 to 0.90 (step 0.05) to minimize validation cost.

    Why we do this:
    Default 0.50 assumes missing a churner costs the same as sending an unnecessary
    offer. In reality, missing a churner costs INR 1,200 (4x more than INR 300),
    so a lower alert threshold saves the business money.

    Input:
        y_val (array-like): True validation churn labels.
        val_probs (array-like): Predicted churn probabilities on validation rows.

    Output:
        tuple: (best_threshold, best_metrics, threshold_curve_df)
    """
 
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]
    rows = []

    for thr in thresholds:
        preds = (val_probs >= thr).astype(int)
        metrics = evaluate_predictions(y_val, preds)
        metrics["threshold"] = thr
        rows.append(metrics)

    curve_df = pd.DataFrame(rows)

 
    best_idx = curve_df["cost_inr"].idxmin()
    best_row = curve_df.loc[best_idx].to_dict()
    return float(best_row["threshold"]), best_row, curve_df


def run_leakage_experiment(df_train, df_val, y_train, y_val):
    """
    Prove the danger of data leakage by comparing Random Forest with and without
    future/target-window columns (closure_request_logged, next_cycle_recharge_inr).

    Input:
        df_train (pd.DataFrame): Training rows.
        df_val (pd.DataFrame): Validation rows.
        y_train (pd.Series): Training target labels.
        y_val (pd.Series): Validation target labels.

    Output:
        dict: Validation accuracy and churn F1 with leakage vs without leakage.
    """
  
    leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leaky_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor(leaky_num, leaky_cat)),
            ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    leaky_pipe.fit(df_train[leaky_num + leaky_cat], y_train)
    leaky_pred = leaky_pipe.predict(df_val[leaky_num + leaky_cat])
    leaky_metrics = evaluate_predictions(y_val, leaky_pred)

    
    clean_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    clean_pipe.fit(df_train[FEATURE_COLUMNS], y_train)
    clean_pred = clean_pipe.predict(df_val[FEATURE_COLUMNS])
    clean_metrics = evaluate_predictions(y_val, clean_pred)

    return {
        "with_leakage": leaky_metrics,
        "without_leakage": clean_metrics,
    }


def run_part_b_pipeline(
    clean_dir=os.path.join("data", "clean"),
    outputs_dir="outputs",
):
    """
    Execute the complete Part B churn prediction workflow end-to-end.

    Input:
        clean_dir (str): Directory containing cleaned subscribers.csv and recharges.csv.
        outputs_dir (str): Directory where churn_model.joblib and test_scores.csv go.

    Output:
        dict: Detailed results for every checkpoint in Part B.
    """
    os.makedirs(outputs_dir, exist_ok=True)


    subs = pd.read_csv(os.path.join(clean_dir, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(clean_dir, "recharges.csv"))
    df = build_feature_table(subs, rech)

    recency_missing_count = int(df["recency_days"].isna().sum())
    class_balance = {
        "total": int(len(df)),
        "churned": int(df[TARGET_COLUMN].sum()),
        "churn_pct": round(float(df[TARGET_COLUMN].mean() * 100), 2),
    }


    y = df[TARGET_COLUMN]
    df_temp, df_test, y_temp, y_test = train_test_split(
        df, y, test_size=0.2, stratify=y, random_state=42
    )
   
    df_train, df_val, y_train, y_val = train_test_split(
        df_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )

    split_summary = {
        "train_rows": int(len(df_train)),
        "train_churners": int(y_train.sum()),
        "val_rows": int(len(df_val)),
        "val_churners": int(y_val.sum()),
        "test_rows": int(len(df_test)),
        "test_churners": int(y_test.sum()),
    }

    X_train = df_train[FEATURE_COLUMNS]
    X_val = df_val[FEATURE_COLUMNS]
    X_test = df_test[FEATURE_COLUMNS]

    leakage_results = run_leakage_experiment(df_train, df_val, y_train, y_val)


    prep_only = build_preprocessor()
    X_train_transformed = prep_only.fit_transform(X_train)
    X_val_transformed = prep_only.transform(X_val)


    num_pipe = prep_only.named_transformers_["num"]
    age_idx = NUMERIC_FEATURES.index("age")
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")
    learned_median_age = float(num_pipe.named_steps["imputer"].statistics_[age_idx])
    learned_tenure_mean = float(num_pipe.named_steps["scaler"].mean_[tenure_idx])
    full_tenure_mean = float(df["tenure_months"].mean())

    
    train_nans = int(np.isnan(X_train_transformed).sum())
    val_nans = int(np.isnan(X_val_transformed).sum())
    assert train_nans == 0 and val_nans == 0, "Missing values remained after preprocessing!"

    preprocessing_info = {
        "output_columns": int(X_train_transformed.shape[1]),
        "learned_median_age": learned_median_age,
        "scaler_mean_tenure_train": round(learned_tenure_mean, 2),
        "full_data_mean_tenure": round(full_tenure_mean, 2),
        "remaining_nans_train": train_nans,
        "remaining_nans_val": val_nans,
    }

    
    majority_pred = np.zeros(len(y_val), dtype=int)
    majority_metrics = evaluate_predictions(y_val, majority_pred)


    lr_default = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    lr_default.fit(X_train, y_train)
    lr_default_val = evaluate_predictions(y_val, lr_default.predict(X_val))


    dt_unrestricted = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("model", DecisionTreeClassifier(random_state=42)),
        ]
    )
    dt_unrestricted.fit(X_train, y_train)
    dt_unrestricted_train_acc = float(accuracy_score(y_train, dt_unrestricted.predict(X_train)))
    dt_unrestricted_val = evaluate_predictions(y_val, dt_unrestricted.predict(X_val))


    rf_default = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    rf_default.fit(X_train, y_train)
    rf_default_train_acc = float(accuracy_score(y_train, rf_default.predict(X_train)))
    rf_default_val = evaluate_predictions(y_val, rf_default.predict(X_val))


    depth_sweep = []
    for depth in range(1, 11):
        dt_d = Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                ("model", DecisionTreeClassifier(max_depth=depth, random_state=42)),
            ]
        )
        dt_d.fit(X_train, y_train)
        train_acc = float(accuracy_score(y_train, dt_d.predict(X_train)))
        val_f1 = float(f1_score(y_val, dt_d.predict(X_val), zero_division=0))
        depth_sweep.append(
            {
                "max_depth": depth,
                "train_accuracy": train_acc,
                "val_f1": val_f1,
            }
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

 
    lr_grid = GridSearchCV(
        estimator=Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        param_grid={"model__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)

    rf_param_grid = {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5],
    }
    rf_grid = GridSearchCV(
        estimator=Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                ("model", RandomForestClassifier(random_state=42)),
            ]
        ),
        param_grid=rf_param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)

    tuning_summary = {
        "lr_combinations": len(lr_grid.cv_results_["params"]),
        "lr_total_fits": len(lr_grid.cv_results_["params"]) * 5,
        "lr_best_params": lr_grid.best_params_,
        "lr_best_cv_f1": float(lr_grid.best_score_),
        "lr_best_cv_std": float(lr_grid.cv_results_["std_test_score"][lr_grid.best_index_]),
        "lr_cv_by_C": [
            {
                "C": p["model__C"],
                "mean_f1": float(m),
                "std_f1": float(s),
            }
            for p, m, s in zip(
                lr_grid.cv_results_["params"],
                lr_grid.cv_results_["mean_test_score"],
                lr_grid.cv_results_["std_test_score"],
            )
        ],
        "rf_combinations": len(rf_grid.cv_results_["params"]),
        "rf_total_fits": len(rf_grid.cv_results_["params"]) * 5,
        "rf_best_params": rf_grid.best_params_,
        "rf_best_cv_f1": float(rf_grid.best_score_),
        "rf_best_cv_std": float(rf_grid.cv_results_["std_test_score"][rf_grid.best_index_]),
    }


    best_lr_pipe = lr_grid.best_estimator_
    best_rf_pipe = rf_grid.best_estimator_

    lr_val_probs = best_lr_pipe.predict_proba(X_val)[:, 1]
    rf_val_probs = best_rf_pipe.predict_proba(X_val)[:, 1]

    lr_thr, lr_val_best, lr_curve = find_optimal_threshold(y_val, lr_val_probs)
    rf_thr, rf_val_best, rf_curve = find_optimal_threshold(y_val, rf_val_probs)

    if rf_val_best["cost_inr"] <= lr_val_best["cost_inr"]:
        selected_name = "random_forest"
        selected_pipe = best_rf_pipe
        selected_threshold = rf_thr
    else:
        selected_name = "logistic_regression"
        selected_pipe = best_lr_pipe
        selected_threshold = lr_thr


    lr_test_probs = best_lr_pipe.predict_proba(X_test)[:, 1]
    rf_test_probs = best_rf_pipe.predict_proba(X_test)[:, 1]

    lr_test_metrics = evaluate_predictions(y_test, (lr_test_probs >= lr_thr).astype(int))
    rf_test_metrics = evaluate_predictions(y_test, (rf_test_probs >= rf_thr).astype(int))

  
    no_action_cost = int(COST_MISSED_CHURN * int(y_test.sum()))
    offer_all_cost = int(COST_UNNECESSARY_OFFER * int((y_test == 0).sum()))


    feature_names = best_rf_pipe.named_steps["prep"].get_feature_names_out()
    rf_importances = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": best_rf_pipe.named_steps["model"].feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    lr_coefs = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": best_lr_pipe.named_steps["model"].coef_[0],
        }
    )

   
    model_path = os.path.join(outputs_dir, "churn_model.joblib")
    joblib.dump(selected_pipe, model_path)
    reloaded_pipe = joblib.load(model_path)

    selected_test_probs = selected_pipe.predict_proba(X_test)[:, 1]
    reloaded_test_probs = reloaded_pipe.predict_proba(X_test)[:, 1]
    reload_exact_match = bool(np.array_equal(selected_test_probs, reloaded_test_probs))
    max_reload_diff = float(np.max(np.abs(selected_test_probs - reloaded_test_probs)))

   
    test_scores = pd.DataFrame(
        {
            "subscriber_id": df_test["subscriber_id"].values,
            "churn_probability": selected_test_probs,
            "churned": y_test.values,
        }
    )
    scores_path = os.path.join(outputs_dir, "test_scores.csv")
    test_scores.to_csv(scores_path, index=False)

    return {
        "recency_missing_count": recency_missing_count,
        "class_balance": class_balance,
        "split_summary": split_summary,
        "leakage_results": leakage_results,
        "preprocessing_info": preprocessing_info,
        "majority_metrics": majority_metrics,
        "lr_default_val": lr_default_val,
        "dt_unrestricted": {
            "train_accuracy": dt_unrestricted_train_acc,
            "val_metrics": dt_unrestricted_val,
        },
        "rf_default": {
            "train_accuracy": rf_default_train_acc,
            "val_metrics": rf_default_val,
        },
        "depth_sweep": pd.DataFrame(depth_sweep),
        "tuning_summary": tuning_summary,
        "validation_thresholds": {
            "lr_threshold": lr_thr,
            "lr_val_best": lr_val_best,
            "rf_threshold": rf_thr,
            "rf_val_best": rf_val_best,
        },
        "test_evaluation": {
            "selected_model": selected_name,
            "selected_threshold": selected_threshold,
            "lr_test": lr_test_metrics,
            "rf_test": rf_test_metrics,
            "no_action_cost": no_action_cost,
            "offer_all_cost": offer_all_cost,
        },
        "rf_top5_features": rf_importances.head(5).reset_index(drop=True),
        "lr_coefficients": lr_coefs,
        "persistence": {
            "model_path": model_path,
            "scores_path": scores_path,
            "reload_exact_match": reload_exact_match,
            "max_reload_diff": max_reload_diff,
            "test_scores_rows": int(len(test_scores)),
        },
    }
