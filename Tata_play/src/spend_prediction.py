"""
spend_prediction.py -- Part C: Collinearity Analysis & Next-Cycle Spend Model.

What this module does:
1. Computes the correlation matrix among viewing features and flags pairs with |r| > 0.9.
2. Uses retained subscribers (churned == 0) to train LinearRegression, Ridge, and
   Lasso spend models predicting next_cycle_recharge_inr from 7 features.
3. Tunes Ridge and Lasso alpha via 5-fold GridSearchCV on the training set.
4. Evaluates R^2, MAE, and RMSE on the held-out test set and checks which redundant
   features Lasso shrinks to exact zero.
5. Runs a 5-subsample stability experiment comparing coefficient variance between
   unregularized LinearRegression and Ridge(alpha=30).
"""

import os
import numpy as np
import pandas as pd

from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler



VIEWING_COLS = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]


SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]


ALPHA_GRID = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def analyze_collinearity(subs_df):
    """
    Compute the correlation matrix of the four viewing columns and identify
    every unique feature pair whose absolute correlation exceeds 0.9.

    Input:
        subs_df (pd.DataFrame): Clean subscribers table.

    Output:
        dict: Full 4x4 correlation matrix DataFrame and list of high-correlation pairs.
    """
    corr_matrix = subs_df[VIEWING_COLS].corr()
    high_pairs = []

    for i in range(len(VIEWING_COLS)):
        for j in range(i + 1, len(VIEWING_COLS)):
            c1, c2 = VIEWING_COLS[i], VIEWING_COLS[j]
            val = float(corr_matrix.loc[c1, c2])
            if abs(val) > 0.9:
                high_pairs.append({"feature_1": c1, "feature_2": c2, "correlation": val})

    return {
        "corr_matrix": corr_matrix,
        "high_pairs": high_pairs,
    }


def evaluate_regression(y_true, y_pred):
    """
    Calculate R^2, MAE, and RMSE for regression predictions.

    Input:
        y_true (array-like): Actual next-cycle recharge amounts.
        y_pred (array-like): Predicted next-cycle recharge amounts.

    Output:
        dict: r2, mae, rmse floats.
    """
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
    }


def run_stability_experiment(X_train, y_train):
    """
    Measure how much the standardized coefficient of hours_watched_per_week jumps
    across 5 random 80% subsamples for LinearRegression vs Ridge(alpha=30).

    Why we do this:
    When features are strongly collinear (like total hours, HD hours, and sports
    hours), ordinary least squares can swing wildly between correlated variables
    from sample to sample. Ridge shrinks correlated weights together, making them
    far more stable.

    Input:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training target.

    Output:
        dict: Per-subsample coefficients and population/sample standard deviations.
    """
    hours_idx = SPEND_FEATURES.index("hours_watched_per_week")
    lr_coefs = []
    ridge_coefs = []

    for k in range(5):
      
        X_sub = X_train.sample(frac=0.8, random_state=k)
        y_sub = y_train.loc[X_sub.index]

        lr_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
        lr_pipe.fit(X_sub, y_sub)
        lr_coefs.append(float(lr_pipe.named_steps["model"].coef_[hours_idx]))

        ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))])
        ridge_pipe.fit(X_sub, y_sub)
        ridge_coefs.append(float(ridge_pipe.named_steps["model"].coef_[hours_idx]))

    return {
        "lr_hours_coefs": lr_coefs,
        "ridge_hours_coefs": ridge_coefs,
        "lr_std_ddof0": float(np.std(lr_coefs, ddof=0)),
        "ridge_std_ddof0": float(np.std(ridge_coefs, ddof=0)),
        "lr_std_ddof1": float(np.std(lr_coefs, ddof=1)),
        "ridge_std_ddof1": float(np.std(ridge_coefs, ddof=1)),
    }


def run_spend_modeling(clean_dir=os.path.join("data", "clean")):
    """
    Execute collinearity analysis, train/tune spend models, and run stability check.

    Input:
        clean_dir (str): Path to data/clean/.

    Output:
        dict: Collinearity output, train/test split sizes, model metrics,
              Lasso zero coefficients, stability results, and best Ridge pipeline.
    """
    subs = pd.read_csv(os.path.join(clean_dir, "subscribers.csv"))

    
    collinearity = analyze_collinearity(subs)

  
    active = subs[subs["churned"] == 0].copy()
    X = active[SPEND_FEATURES]
    y = active["next_cycle_recharge_inr"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    lr_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    lr_cv_r2 = float(cross_val_score(lr_pipe, X_train, y_train, cv=5, scoring="r2").mean())
    lr_pipe.fit(X_train, y_train)
    lr_test_metrics = evaluate_regression(y_test, lr_pipe.predict(X_test))

  
    ridge_grid = GridSearchCV(
        estimator=Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
        param_grid={"model__alpha": ALPHA_GRID},
        cv=5,
        scoring="r2",
    )
    ridge_grid.fit(X_train, y_train)
    best_ridge_pipe = ridge_grid.best_estimator_
    ridge_test_metrics = evaluate_regression(y_test, best_ridge_pipe.predict(X_test))

.
    lasso_grid = GridSearchCV(
        estimator=Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))]),
        param_grid={"model__alpha": ALPHA_GRID},
        cv=5,
        scoring="r2",
    )
    lasso_grid.fit(X_train, y_train)
    best_lasso_pipe = lasso_grid.best_estimator_
    lasso_test_metrics = evaluate_regression(y_test, best_lasso_pipe.predict(X_test))

  
    lasso_coefs = pd.DataFrame(
        {
            "feature": SPEND_FEATURES,
            "coefficient": best_lasso_pipe.named_steps["model"].coef_,
        }
    )
    lasso_zero_features = lasso_coefs.loc[lasso_coefs["coefficient"] == 0.0, "feature"].tolist()

  
    stability = run_stability_experiment(X_train, y_train)

    return {
        "collinearity": collinearity,
        "split_sizes": {"train_rows": int(len(X_train)), "test_rows": int(len(X_test))},
        "models": {
            "linear_regression": {
                "best_alpha": None,
                "cv_r2": lr_cv_r2,
                **lr_test_metrics,
            },
            "ridge": {
                "best_alpha": float(ridge_grid.best_params_["model__alpha"]),
                "cv_r2": float(ridge_grid.best_score_),
                **ridge_test_metrics,
            },
            "lasso": {
                "best_alpha": float(lasso_grid.best_params_["model__alpha"]),
                "cv_r2": float(lasso_grid.best_score_),
                **lasso_test_metrics,
            },
        },
        "lasso_coefficients": lasso_coefs,
        "lasso_zero_features": lasso_zero_features,
        "stability": stability,
        "best_ridge_pipeline": best_ridge_pipe,
    }
