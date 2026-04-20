"""
Earthquake data processing pipeline.

Loads raw USGS earthquake data, identifies aftershock episodes,
performs DBSCAN clustering and anomaly detection, and computes
risk scores for each episode.
"""

import pandas as pd
import numpy as np
from math import radians, cos, sin, asin, sqrt
from src.analyzer import run_full_analysis

# =======================================
# STEP 1: LOAD AND CLEAN RAW DATA
# =======================================
def load_and_clean_data(file_path):
    """Load and perform initial cleaning"""
    df = pd.read_csv(file_path)
    
    # Select needed columns
    columns_needed = [
        "time", "latitude", "longitude", "depth", "mag", "magType",
        "gap", "dmin", "rms", "net", "id", "updated", "place", "type", "status"
    ]
    
    df = df[columns_needed]
    
    # Fill missing values
    df['gap'] = df['gap'].fillna(df['gap'].median())
    df['dmin'] = df['dmin'].fillna(df['dmin'].median())
    
    # Filter data
    df = df[df["type"] == "earthquake"]
    df = df[df["status"] == "reviewed"]
    df = df[df["magType"].isin(["mw", "ml", "mb", "mww", "mwr"])]
    df = df[df["net"] == "us"]
    
    # Remove duplicates
    df['time'] = pd.to_datetime(df['time'])
    df['updated'] = pd.to_datetime(df['updated'])
    df = df.sort_values('updated', ascending=False)
    df = df.drop_duplicates(subset="id", keep="first")
    df = df.sort_values('time').reset_index(drop=True)
    
    return df


# =======================================
# STEP 2: ADD QUALITY FLAGS
# =======================================
def add_quality_flags(df):
    """Add quality assessment flags"""
    def quality_flag(row):
        if row['status'] == 'reviewed' and row['gap'] < 100 and row['rms'] < 1:
            return "good"
        elif row['gap'] < 180:
            return "medium"
        else:
            return "weak"
    
    df['quality_flag'] = df.apply(quality_flag, axis=1)
    return df


# =======================================
# STEP 3: ADD TIME-BASED FEATURES
# =======================================
def add_time_features(df):
    """Extract time-based features"""
    df['year'] = df['time'].dt.year
    df['month'] = df['time'].dt.month
    df['day'] = df['time'].dt.day
    df['hour'] = df['time'].dt.hour
    df['days_since_previous_event'] = df['time'].diff().dt.total_seconds() / (3600 * 24)
    df['days_since_previous_event'] = df['days_since_previous_event'].fillna(0)
    
    # Rolling statistics
    df = df.set_index('time')
    df['rolling_event_count_1d'] = df['mag'].rolling('1D').count()
    df['rolling_event_count_3d'] = df['mag'].rolling('3D').count()
    df['rolling_event_count_7d'] = df['mag'].rolling('7D').count()
    df = df.reset_index()
    
    return df


# =======================================
# STEP 4: HAVERSINE DISTANCE
# =======================================
def haversine(lat1, lon1, lat2, lon2):
    """Calculate distance between two points"""
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371  # Earth radius in km
    return c * r


# =======================================
# STEP 5: IDENTIFY MAINSHOCKS & EPISODES
# =======================================
def get_radius_time(mag):
    """Get search radius and time window based on magnitude"""
    if mag >= 7:
        return 150, 30
    elif mag >= 6:
        return 100, 14
    else:
        return 50, 7


def create_episodes(df):
    """Create episodes around mainshocks"""
    df['mainshock_candidate'] = (df['mag'] >= 5.0).astype(int)
    
    episodes = []
    
    for i, row in df[df['mainshock_candidate'] == 1].iterrows():
        mainshock_time = row['time']
        main_lat = row['latitude']
        main_lon = row['longitude']
        main_mag = row['mag']
        
        radius_km, days_window = get_radius_time(main_mag)
        
        # Time window filter
        mask_time = (
            (df['time'] >= mainshock_time) &
            (df['time'] <= mainshock_time + pd.Timedelta(days=days_window))
        )
        
        temp = df[mask_time].copy()
        
        # Distance filter
        temp['distance'] = temp.apply(
            lambda x: haversine(main_lat, main_lon, x['latitude'], x['longitude']),
            axis=1
        )
        temp = temp[temp['distance'] <= radius_km]
        temp['episode_id'] = i
        
        episodes.append(temp)
    
    if not episodes:
        return pd.DataFrame()
    
    episodes_df = pd.concat(episodes, ignore_index=True)
    
    # Add episode metadata
    event_counts = episodes_df.groupby('episode_id').size().reset_index(name='event_count')
    episodes_df = episodes_df.merge(event_counts, on='episode_id')
    
    # Sort and add time differences
    episodes_df = episodes_df.sort_values(['episode_id', 'time'])
    episodes_df['time_diff_hours'] = episodes_df.groupby('episode_id')['time'].diff().dt.total_seconds() / 3600
    
    # Days since mainshock
    episodes_df['days_since_mainshock'] = (
        episodes_df['time'] - episodes_df.groupby('episode_id')['time'].transform('min')
    ).dt.days
    
    return episodes_df


# =======================================
# MAIN PIPELINE
# =======================================
def main():
    """Run complete pipeline"""
    
    print("=" * 50)
    print("EARTHQUAKE DATA PROCESSING PIPELINE")
    print("=" * 50)
    
    # Step 1: Load & Clean
    print("\nLoading raw data...")
    df = load_and_clean_data("data/raw/query.csv")
    print(f"Loaded {len(df)} records")
    
    # Step 2: Quality flags
    print("\nAdding quality flags...")
    df = add_quality_flags(df)
    print(f"Quality flags: {df['quality_flag'].value_counts().to_dict()}")
    
    # Step 3: Time features
    print("\nAdding time-based features...")
    df = add_time_features(df)
    print("Time features added")
    
    # Step 4: Create episodes
    print("\nCreating episodes around mainshocks...")
    episodes_df = create_episodes(df)
    
    if episodes_df.empty:
        print("No episodes found!")
        return
    
    print(f"Created {episodes_df['episode_id'].nunique()} episodes")
    print(f"Total episode events: {len(episodes_df)}")
    
    # Step 5: Run analyzer
    print("\nRunning analysis and clustering...")
    episode_summary, final_df, scaler, db, iso = run_full_analysis(episodes_df)
    print("Analysis complete")
    print(f"   - Clusters: {episode_summary['cluster'].nunique()}")
    print(f"   - Risk levels: {episode_summary['risk_level'].value_counts().to_dict()}")
    
    # Step 6: Save processed data
    print("\nSaving processed data...")
    episode_summary.to_csv("data/processed/episode_summary.csv", index=False)
    final_df.to_csv("data/processed/final_earthquake_data.csv", index=False)
    print("Data saved to data/processed/")
    
    print("\n" + "=" * 50)
    print("PIPELINE COMPLETE")
    print("=" * 50)
    print("\nRun the Streamlit app:")
    print("  streamlit run app.py")
    

if __name__ == "__main__":
    main()
