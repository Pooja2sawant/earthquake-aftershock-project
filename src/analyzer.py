# src/analyzer.py

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest


# --------------------------------------------------
# STEP 1: Create Episode Summary
# --------------------------------------------------
def create_episode_summary(episodes_df):

    episode_summary = episodes_df.groupby("episode_id").agg({
        "mag": ["count", "mean", "max"],
        "distance": "mean",
        "depth": "mean",
        "time_diff_hours": "mean"
    }).reset_index()

    episode_summary.columns = [
        "episode_id",
        "event_count",
        "avg_mag",
        "max_mag",
        "avg_distance",
        "avg_depth",
        "mean_time_gap"
    ]

    episode_summary = episode_summary.fillna(0)

    # Additional features
    episode_summary["event_density"] = episode_summary["event_count"] / (
        episode_summary["mean_time_gap"] + 1
    )

    episode_summary["mag_range"] = (
        episode_summary["max_mag"] - episode_summary["avg_mag"]
    )

    return episode_summary


# --------------------------------------------------
# STEP 2: Apply Clustering (DBSCAN)
# --------------------------------------------------
def apply_clustering(episode_summary):

    features = episode_summary[[
        "event_count",
        "avg_mag",
        "avg_distance",
        "event_density",
        "mag_range"
    ]]
   
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    db = DBSCAN(eps=0.8, min_samples=3)
    episode_summary["cluster"] = db.fit_predict(scaled)

    return episode_summary, scaler, db


# --------------------------------------------------
# STEP 3: Detect Anomalies
# --------------------------------------------------
def detect_anomalies(episode_summary):
    

    features = episode_summary[[
    "event_count",
    "avg_mag",
    "avg_distance",
    "event_density",
    "mag_range"
]]

    iso = IsolationForest(contamination=0.1, random_state=42)
    episode_summary["anomaly"] = iso.fit_predict(features)

    return episode_summary, iso


# --------------------------------------------------
# STEP 4: Calculate Risk Score
# --------------------------------------------------
def calculate_risk(episode_summary):

    features = episode_summary[[
        "event_count",
        "avg_mag",
        "avg_distance",
        "event_density"
    ]]

    scaler2 = MinMaxScaler()
    scaled_features = scaler2.fit_transform(features)

    scaled_df = pd.DataFrame(
        scaled_features,
        columns=features.columns
    )

    episode_summary["activity_score"] = (
        0.35 * scaled_df["event_count"] +
        0.25 * scaled_df["event_density"] +
        0.2 * scaled_df["avg_distance"] +
        0.2 * scaled_df["avg_mag"]
    )

    # Convert to label
    def risk_label(score):
        if score > 0.7:
            return "High Activity"
        elif score > 0.4:
            return "Moderate Activity"
        else:
            return "Low Activity"

    episode_summary["risk_level"] = episode_summary["activity_score"].apply(risk_label)

    return episode_summary


# --------------------------------------------------
# FINAL PIPELINE FUNCTION
# --------------------------------------------------
def run_full_analysis(episodes_df):

    # Step 1
    episode_summary = create_episode_summary(episodes_df)

    # Step 2
    episode_summary, scaler, db = apply_clustering(episode_summary)

    # Step 3
    episode_summary, iso = detect_anomalies(episode_summary)

    # Step 4
    episode_summary = calculate_risk(episode_summary)

    # Merge data
    final_df = episodes_df.merge(
        episode_summary,
        on="episode_id",
        how="left"
    )

    # Save trained models
    import joblib
    joblib.dump(iso, "model/anomaly_model.pkl")
    joblib.dump(db, "model/dbscan_model.pkl")

    # Return results
    return episode_summary, final_df, scaler, db, iso

# Add this at the very end of analyzer.py
if __name__ == "__main__":
    # Load your actual data (adjust path as needed)
    episodes_df = pd.read_csv("final_earthquake_data.csv")  # or whatever your input file is
    
    # Run the analysis (this will save the models)
    summary, final_df, scaler, db, iso = run_full_analysis(episodes_df)
    
    # Optionally save the results
    summary.to_csv("episode_summary.csv", index=False)
    final_df.to_csv("final_earthquake_data_with_analysis.csv", index=False)
    
    print("Analysis complete! Models saved to model/ folder.")    # Add this at the very end of analyzer.py
   