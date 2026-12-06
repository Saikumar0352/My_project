"""
segmentation.py -- Part C: K-Means Subscriber Segmentation & Profiling.

What this module does:
1. Standardizes tenure_months, hours_watched_per_week, and monthly_recharge_inr
   across all 2,400 clean subscribers.
2. Evaluates K-means clustering for K = 2..8 using inertia (elbow method)
   and silhouette score.
3. Fits the chosen K=4 segmentation model, profiles every cluster using
   business metrics (including churn rate post-hoc), and assigns clear
   business names and actions.
4. Manually assigns a new subscriber (tenure=4, hours=15, recharge=520) by
   computing scaled Euclidean distances to each centroid and verifies exact
   agreement with kmeans.predict().
5. Saves outputs/segments.csv for all 2,400 subscribers.
"""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler



CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]


def evaluate_k_range(X_scaled, k_min=2, k_max=8):
    """
    Fit KMeans for each K from k_min to k_max and record inertia and silhouette score.

    Why we standardize first:
    monthly_recharge_inr is around 200-1000 while tenure_months is 0-60. Without
    StandardScaler, distance calculations would be dominated by rupee amounts.

    Input:
        X_scaled (np.ndarray): Standardized 3-column subscriber array.
        k_min (int): Smallest cluster count to test (default 2).
        k_max (int): Largest cluster count to test (default 8).

    Output:
        pd.DataFrame: Columns k, inertia, silhouette_score.
    """
    rows = []
    for k in range(k_min, k_max + 1):

        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        rows.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette_score": sil,
            }
        )
    return pd.DataFrame(rows)


def name_and_recommend_segments(profile_df):
    """
    Assign business names and retention/engagement actions to each K=4 cluster.

    Rules from specification:
    - Highest mean monthly_recharge_inr -> "Premium"
    - Highest churn rate -> "At-Risk"
    - Remaining two segments named clearly by tenure and viewing/spend behavior.

    Input:
        profile_df (pd.DataFrame): Cluster summary table with mean metrics.

    Output:
        tuple: (name_map, action_map) keyed by segment_id (int).
    """

    premium_id = int(profile_df.loc[profile_df["mean_monthly_recharge_inr"].idxmax(), "segment_id"])
    at_risk_id = int(profile_df.loc[profile_df["churn_rate"].idxmax(), "segment_id"])

    name_map = {}
    action_map = {}

    for _, row in profile_df.iterrows():
        sid = int(row["segment_id"])
        if sid == premium_id:
            name_map[sid] = "Premium"
            action_map[sid] = (
                "Protect with priority 24h tech support, loyalty perks, and VIP renewal reminders."
            )
        elif sid == at_risk_id:
            name_map[sid] = "At-Risk"
            action_map[sid] = (
                "Target early with onboarding check-ins, auto-renew setup nudges, and retention offers."
            )
        elif row["mean_hours_watched_per_week"] >= 15.0:
            name_map[sid] = "Loyal Family"
            action_map[sid] = (
                "Cross-sell relevant regional or HD add-on packs and reward annual commitment."
            )
        else:
            name_map[sid] = "Budget Steady"
            action_map[sid] = (
                "Keep pricing predictable and encourage low-friction UPI auto-renew."
            )

    return name_map, action_map


def manual_assign_new_subscriber(scaler, kmeans, profile_df, name_map):
    """
    Manually assign a new subscriber (tenure=4, hours=15, recharge=520) by hand
    using scaled Euclidean distances, and verify against kmeans.predict().

    Input:
        scaler (StandardScaler): Fitted scaler from the 2,400 subscribers.
        kmeans (KMeans): Fitted K=4 KMeans model.
        profile_df (pd.DataFrame): Cluster summary table.
        name_map (dict): Mapping from segment_id -> segment_name.

    Output:
        dict: Standardized vector, per-centroid distances, nearest segment,
              and boolean confirming agreement with kmeans.predict().
    """

    new_sub = pd.DataFrame(
        [
            {
                "tenure_months": 4,
                "hours_watched_per_week": 15.0,
                "monthly_recharge_inr": 520,
            }
        ]
    )


    manual_scaled = (new_sub.values[0] - scaler.mean_) / scaler.scale_
    sklearn_scaled = scaler.transform(new_sub)[0]
    assert np.allclose(manual_scaled, sklearn_scaled), "Manual scaling mismatch!"


    distances = []
    for cid in range(kmeans.n_clusters):
        centroid = kmeans.cluster_centers_[cid]
        dist = float(np.sqrt(np.sum((manual_scaled - centroid) ** 2)))
        distances.append(
            {
                "segment_id": cid,
                "segment_name": name_map[cid],
                "distance": dist,
            }
        )

    dist_df = pd.DataFrame(distances).sort_values("distance").reset_index(drop=True)
    manual_nearest_id = int(dist_df.loc[0, "segment_id"])

    predict_id = int(kmeans.predict(sklearn_scaled.reshape(1, -1))[0])
    assert manual_nearest_id == predict_id, "Manual nearest centroid disagrees with kmeans.predict!"

    return {
        "raw_input": new_sub.iloc[0].to_dict(),
        "standardized_values": {
            col: float(val) for col, val in zip(CLUSTER_FEATURES, manual_scaled)
        },
        "distances": dist_df,
        "manual_nearest_id": manual_nearest_id,
        "manual_nearest_name": name_map[manual_nearest_id],
        "kmeans_predict_id": predict_id,
        "agrees_with_predict": manual_nearest_id == predict_id,
    }


def run_segmentation(
    clean_dir=os.path.join("data", "clean"),
    outputs_dir="outputs",
    chosen_k=4,
):
    """
    Run the complete Part C segmentation workflow and write outputs/segments.csv.

    Input:
        clean_dir (str): Path to data/clean/.
        outputs_dir (str): Path to outputs/.
        chosen_k (int): Selected number of clusters (default 4).

    Output:
        dict: K-sweep table, segment profiles, manual assignment verification,
              and output file path.
    """
    os.makedirs(outputs_dir, exist_ok=True)

    subs = pd.read_csv(os.path.join(clean_dir, "subscribers.csv"))
    X = subs[CLUSTER_FEATURES]


    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

   
    k_eval_df = evaluate_k_range(X_scaled, k_min=2, k_max=8)

   
    kmeans = KMeans(n_clusters=chosen_k, n_init=10, random_state=42)
    cluster_ids = kmeans.fit_predict(X_scaled)

 
    profile_source = subs.copy()
    profile_source["segment_id"] = cluster_ids

    profile_df = (
        profile_source.groupby("segment_id", as_index=False)
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure_months=("tenure_months", "mean"),
            mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
            mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
    )

    name_map, action_map = name_and_recommend_segments(profile_df)
    profile_df["segment_name"] = profile_df["segment_id"].map(name_map)
    profile_df["recommended_action"] = profile_df["segment_id"].map(action_map)


    new_sub_check = manual_assign_new_subscriber(scaler, kmeans, profile_df, name_map)

   
    segments_out = pd.DataFrame(
        {
            "subscriber_id": subs["subscriber_id"],
            "segment_id": cluster_ids,
            "segment_name": pd.Series(cluster_ids).map(name_map),
        }
    )
    segments_path = os.path.join(outputs_dir, "segments.csv")
    segments_out.to_csv(segments_path, index=False)

    return {
        "k_eval": k_eval_df,
        "chosen_k": chosen_k,
        "profiles": profile_df,
        "new_subscriber_check": new_sub_check,
        "segments_path": segments_path,
        "segments_rows": int(len(segments_out)),
    }
