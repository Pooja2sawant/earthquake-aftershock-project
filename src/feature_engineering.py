"""
Feature Engineering Module for Prediction Models
Extracts features from episode data for ML training
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def load_episode_data(episode_summary_path, final_data_path):
    """Load and merge episode and event data"""
    episodes = pd.read_csv(episode_summary_path)
    events = pd.read_csv(final_data_path)
    
    # Convert time columns to datetime
    events['time'] = pd.to_datetime(events['time'], errors='coerce')
    
    return episodes.sort_values('episode_id'), events.sort_values('time')


def create_lagged_features(episodes_df):
    """Create time-lagged features from episode history"""
    episodes_df = episodes_df.copy()
    
    # Lag features (previous episode stats)
    episodes_df['prev_event_count'] = episodes_df['event_count'].shift(1).fillna(0)
    episodes_df['prev_avg_mag'] = episodes_df['avg_mag'].shift(1).fillna(0)
    episodes_df['prev_max_mag'] = episodes_df['max_mag'].shift(1).fillna(0)
    episodes_df['prev_event_density'] = episodes_df['event_density'].shift(1).fillna(0)
    
    # Rate of change features
    episodes_df['event_count_trend'] = (
        episodes_df['event_count'] - episodes_df['prev_event_count']
    ).fillna(0)
    
    episodes_df['mag_trend'] = (
        episodes_df['avg_mag'] - episodes_df['prev_avg_mag']
    ).fillna(0)
    
    # Velocity features (events per unit time)
    episodes_df['event_velocity'] = episodes_df['event_count'] / (
        episodes_df['mean_time_gap'] + 1
    )
    
    # Spatial dispersion
    episodes_df['spatial_dispersion'] = episodes_df['avg_distance']
    
    return episodes_df


def create_target_aftershock_probability(episodes_df):
    """Target: Will aftershock occur in next 24 hours? (Binary)"""
    episodes_df = episodes_df.copy()
    
    # Next episode exists and occurs within 24 hours
    time_to_next = episodes_df.index.to_series().diff(-1).fillna(1).values
    episodes_df['target_aftershock_24h'] = (time_to_next <= 1).astype(int)
    
    return episodes_df


def create_target_magnitude_prediction(episodes_df):
    """Target: Magnitude of next event (Continuous)"""
    episodes_df = episodes_df.copy()
    
    # Next event magnitude
    episodes_df['target_next_magnitude'] = episodes_df['avg_mag'].shift(-1)
    episodes_df['target_next_magnitude'] = episodes_df['target_next_magnitude'].fillna(
        episodes_df['avg_mag'].mean()
    )
    
    return episodes_df


def create_target_time_to_next_event(episodes_df):
    """Target: Hours to next event (Continuous)"""
    episodes_df = episodes_df.copy()
    
    # Use mean_time_gap as indicator of next event timing
    episodes_df['target_time_to_next_hours'] = episodes_df['mean_time_gap'] * 24
    episodes_df['target_time_to_next_hours'] = episodes_df[
        'target_time_to_next_hours'
    ].fillna(episodes_df['mean_time_gap'].mean() * 24)
    
    return episodes_df


def create_target_risk_escalation(episodes_df):
    """Target: Risk level escalation (Binary - will increase?)"""
    episodes_df = episodes_df.copy()
    
    # Next activity score higher than current?
    next_activity = episodes_df['activity_score'].shift(-1)
    episodes_df['target_risk_escalates'] = (
        next_activity > episodes_df['activity_score']
    ).astype(int).fillna(0)
    
    return episodes_df


def create_target_event_count_7d(episodes_df):
    """Target: Event count in next 7 days (Integer)"""
    episodes_df = episodes_df.copy()
    
    # Rolling 7-day count predictor
    episodes_df['target_events_next_7d'] = episodes_df['event_count'].rolling(
        window=7, min_periods=1
    ).mean().shift(-1).fillna(episodes_df['event_count'].mean())
    
    episodes_df['target_events_next_7d'] = episodes_df[
        'target_events_next_7d'
    ].clip(lower=0).astype(int)
    
    return episodes_df


def create_target_spatial_prediction(episodes_df):
    """Target: Next cluster location (Classification)"""
    episodes_df = episodes_df.copy()
    
    # Next cluster
    episodes_df['target_next_cluster'] = episodes_df['cluster'].shift(-1).fillna(
        episodes_df['cluster'].mode()[0] if len(episodes_df['cluster'].mode()) > 0 else 0
    ).astype(int)
    
    return episodes_df


def prepare_prediction_data(episode_summary_path, final_data_path):
    """Complete feature engineering pipeline"""
    
    print("Loading data...")
    episodes_df, events_df = load_episode_data(episode_summary_path, final_data_path)
    
    print("Creating lagged features...")
    episodes_df = create_lagged_features(episodes_df)
    
    print("Creating prediction targets...")
    episodes_df = create_target_aftershock_probability(episodes_df)
    episodes_df = create_target_magnitude_prediction(episodes_df)
    episodes_df = create_target_time_to_next_event(episodes_df)
    episodes_df = create_target_risk_escalation(episodes_df)
    episodes_df = create_target_event_count_7d(episodes_df)
    episodes_df = create_target_spatial_prediction(episodes_df)
    
    # Drop NaN rows
    episodes_df = episodes_df.dropna(subset=[
        'target_aftershock_24h',
        'target_next_magnitude',
        'target_time_to_next_hours',
        'target_risk_escalates',
        'target_events_next_7d',
        'target_next_cluster'
    ])
    
    print(f"Prepared {len(episodes_df)} episodes for prediction")
    
    return episodes_df


def get_feature_columns():
    """Returns list of feature columns for models"""
    return [
        'event_count',
        'avg_mag',
        'max_mag',
        'avg_distance',
        'event_density',
        'mag_range',
        'prev_event_count',
        'prev_avg_mag',
        'event_count_trend',
        'mag_trend',
        'event_velocity',
        'spatial_dispersion'
    ]


if __name__ == "__main__":
    # Test the pipeline
    data = prepare_prediction_data(
        'data/processed/episode_summary.csv',
        'data/processed/final_earthquake_data.csv'
    )
    print("\nDataset shape:", data.shape)
    print("\nTarget columns:")
    for col in data.columns:
        if col.startswith('target_'):
            print(f"  - {col}: {data[col].dtype}")
