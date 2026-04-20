import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


# ---------------------------
# MAGNITUDE HISTOGRAM
# ---------------------------
def plot_magnitude_hist(df):
    """Distribution of earthquake magnitudes"""
    if df.empty or 'mag' not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No magnitude data available")
        return fig
    
    return px.histogram(
        df, 
        x="mag", 
        nbins=30, 
        title="Magnitude Distribution",
        labels={"mag": "Magnitude", "count": "Frequency"}
    )


# ---------------------------
# MONTHLY COUNTS
# ---------------------------
def plot_monthly_counts(df):
    """Number of earthquakes per month"""
    df = df.copy()

    df["time"] = pd.to_datetime(
        df["time"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    df = df.dropna(subset=["time"])

    if df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No time data available")
        return fig

    df["month"] = df["time"].dt.to_period("M").astype(str)

    monthly = df.groupby("month").size().reset_index(name="count")

    return px.line(
        monthly, 
        x="month", 
        y="count", 
        title="Monthly Earthquakes",
        labels={"count": "Number of Earthquakes", "month": "Month"},
        markers=True
    )


# ---------------------------
# DEPTH VS MAG
# ---------------------------
def plot_depth_vs_mag(df):
    """Relationship between depth and magnitude"""
    if df.empty or 'depth' not in df.columns or 'mag' not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No depth/magnitude data available")
        return fig
    
    return px.scatter(
        df, 
        x="depth", 
        y="mag", 
        title="Depth vs Magnitude",
        labels={"depth": "Depth (km)", "mag": "Magnitude"},
        opacity=0.6
    )


# ---------------------------
# ROLLING EVENT COUNT (FIXED)
# ---------------------------
def plot_rolling_event_count(df):
    """7-day rolling count of earthquakes"""
    df = df.copy()

    # Convert to datetime
    df["time"] = pd.to_datetime(
        df["time"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    # Remove invalid dates
    df = df.dropna(subset=["time"])

    if df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No time data available")
        return fig

    # Sort before resampling
    df = df.sort_values("time")

    # Set datetime index
    df = df.set_index("time")

    # Resample and then rolling
    daily = df.resample("1D").size()

    rolling = daily.rolling(7).sum().reset_index(name="count")

    return px.line(
        rolling, 
        x="time", 
        y="count", 
        title="7-Day Rolling Event Count",
        labels={"count": "Number of Events", "time": "Date"},
        markers=True
    )


# ---------------------------
# TIME GAP HIST
# ---------------------------
def plot_time_gap_hist(df):
    """Distribution of time gaps between events"""
    df = df.copy()

    # avoid crash if column missing
    if "time_diff_hours" not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="Time gap data not available")
        return fig

    time_gaps = df.dropna(subset=["time_diff_hours"])
    
    if time_gaps.empty:
        fig = go.Figure()
        fig.add_annotation(text="No time gap data available")
        return fig

    # Filter out extreme outliers for better visualization
    time_gaps = time_gaps[time_gaps["time_diff_hours"] < time_gaps["time_diff_hours"].quantile(0.99)]

    return px.histogram(
        time_gaps,
        x="time_diff_hours",
        nbins=50,
        title="Time Gap Distribution",
        labels={"time_diff_hours": "Hours Between Events", "count": "Frequency"}
    )


# ---------------------------
# DECAY CURVE
# ---------------------------
def plot_decay_curve(df):
    """Aftershock decay pattern over time"""
    df = df.copy()

    if "days_since_mainshock" not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="Mainshock timing data not available")
        return fig

    df_clean = df.dropna(subset=["days_since_mainshock"])
    
    if df_clean.empty:
        fig = go.Figure()
        fig.add_annotation(text="No decay data available")
        return fig

    decay = df_clean.groupby("days_since_mainshock").size().reset_index(name="count")

    return px.line(
        decay,
        x="days_since_mainshock",
        y="count",
        title="Aftershock Decay Curve",
        labels={"days_since_mainshock": "Days Since Mainshock", "count": "Number of Events"},
        markers=True
    )


# ---------------------------
# CONSTELLATION MAP
# ---------------------------
def plot_constellation_map(df, eid):
    """Spatial distribution of events in an episode"""
    episode = df[df["episode_id"] == eid].copy()
    if episode.empty:
        fig = go.Figure()
        fig.add_annotation(text=f"No data for episode {eid}")
        return fig

    main = episode.iloc[0]

    episode["lat_shift"] = episode["latitude"] - main["latitude"]
    episode["lon_shift"] = episode["longitude"] - main["longitude"]

    fig = px.scatter(
        episode,
        x="lon_shift",
        y="lat_shift",
        size="mag",
        color="days_since_mainshock",
        title=f"Constellation Map - Episode {eid}",
        labels={
            "lon_shift": "Longitude Shift (°)",
            "lat_shift": "Latitude Shift (°)",
            "days_since_mainshock": "Days Since Mainshock"
        },
        hover_data=["mag", "depth"]
    )

    fig.add_scatter(
        x=[0],
        y=[0],
        mode="markers",
        marker=dict(size=20, symbol="star", color="red"),
        name="Mainshock"
    )

    return fig


# ---------------------------
# CLUSTER BAR
# ---------------------------
def plot_cluster_bar(df):
    """Distribution of episodes across clusters"""
    if "cluster" not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="Cluster data not available")
        return fig
    
    cluster_counts = df["cluster"].value_counts().reset_index()
    cluster_counts.columns = ["cluster", "count"]
    cluster_counts["cluster"] = cluster_counts["cluster"].astype(str)
    
    return px.bar(
        cluster_counts, 
        x="cluster", 
        y="count", 
        title="Cluster Distribution",
        labels={"cluster": "Cluster ID", "count": "Number of Episodes"},
        color="count",
        color_continuous_scale="Viridis"
    )


# ---------------------------
# RISK BAR
# ---------------------------
def plot_risk_bar(df):
    """Distribution of risk levels"""
    # Handle both 'risk_level' and 'risk_label' column names
    risk_col = "risk_level" if "risk_level" in df.columns else "risk_label"
    
    if risk_col not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="Risk level data not available")
        return fig
    
    risk_counts = df[risk_col].value_counts().reset_index()
    risk_counts.columns = [risk_col, "count"]
    
    # Define colors for risk levels
    color_map = {
        "High Activity": "#ff4444",
        "Moderate Activity": "#ffaa00",
        "Low Activity": "#44aa44"
    }
    
    colors = [color_map.get(x, "#999999") for x in risk_counts[risk_col]]
    
    fig = px.bar(
        risk_counts, 
        x=risk_col, 
        y="count", 
        title="Risk Level Distribution",
        labels={risk_col: "Risk Level", "count": "Number of Episodes"}
    )
    
    # Update bar colors
    fig.update_traces(marker_color=colors)
    
    return fig


# ---------------------------
# MAP
# ---------------------------
def plot_map(df):
    """Global earthquake locations"""
    if df.empty or 'latitude' not in df.columns or 'longitude' not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="Location data not available")
        return fig
    
    df_clean = df.dropna(subset=['latitude', 'longitude', 'mag'])
    
    if df_clean.empty:
        fig = go.Figure()
        fig.add_annotation(text="No valid location data available")
        return fig
    
    return px.scatter_mapbox(
        df_clean,
        lat="latitude",
        lon="longitude",
        size="mag",
        color="mag",
        zoom=2,
        mapbox_style="open-street-map",
        title="Earthquake Locations Worldwide",
        labels={"mag": "Magnitude"},
        hover_data=["mag", "depth"]
    )