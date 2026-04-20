import streamlit as st
import pandas as pd
import os
import plotly.express as px
from src.visuals import (
    plot_magnitude_hist,
    plot_monthly_counts,
    plot_depth_vs_mag,
    plot_rolling_event_count,
    plot_time_gap_hist,
    plot_decay_curve,
    plot_constellation_map,
    plot_risk_bar,
    plot_map
)
from src.feature_engineering import get_feature_columns, prepare_prediction_data
from src.prediction_models import EarthquakePredictionModels, train_and_save_models

# PAGE SETUP
st.set_page_config(page_title="Earthquake Analyzer", layout="wide")

st.title("Earthquake Aftershock Analysis")

st.markdown("""
Analyze aftershock activity using historical earthquake records.\
This dashboard helps you explore episodes, view maps and charts, and preview model predictions.
""")

st.markdown("---")

# LOAD DATA
@st.cache_data
def load_data():
    try:
        episode_path = "data/processed/episode_summary.csv"
        final_path = "data/processed/final_earthquake_data.csv"
        
        if not os.path.exists(episode_path) or not os.path.exists(final_path):
            st.warning(
                "Processed data not found.\n\n"
                "Run: python process_data.py"
            )
            return None, None
        
        episode_summary = pd.read_csv(episode_path)
        final_df = pd.read_csv(final_path)
        
        if 'time' in final_df.columns:
            final_df['time'] = pd.to_datetime(final_df['time'], errors='coerce')
        
        return episode_summary, final_df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None


@st.cache_resource
def load_or_train_models():
    """Load trained models or train new ones"""
    feature_cols = get_feature_columns()
    predictor = EarthquakePredictionModels(feature_cols)
    
    if predictor.load('model/predictions'):
        return predictor
    
    try:
        st.info("Training models (first run only)...")
        predictor, _ = train_and_save_models(
            'data/processed/episode_summary.csv',
            'data/processed/final_earthquake_data.csv'
        )
        st.success("Models trained and saved")
        return predictor
    except Exception as e:
        st.error(f"Error training models: {str(e)}")
        return None


episode_summary, final_df = load_data()

if episode_summary is None:
    st.stop()

# Ensure risk level column
if "activity_score" not in episode_summary.columns:
    episode_summary["activity_score"] = (
        0.35 * episode_summary["event_count"] +
        0.25 * episode_summary["event_density"] +
        0.2 * episode_summary["avg_distance"] +
        0.2 * episode_summary["avg_mag"]
    )

if "risk_level" not in episode_summary.columns:
    def get_risk_label(score):
        if score > 0.7:
            return "High Activity"
        elif score > 0.4:
            return "Moderate Activity"
        else:
            return "Low Activity"
    episode_summary["risk_level"] = episode_summary["activity_score"].apply(get_risk_label)

# Initialize session state for page tracking
if 'current_page' not in st.session_state:
    st.session_state.current_page = "Overview"

# SIDEBAR CONTROLS

# Navigation (left sidebar at top)
st.sidebar.header("Navigation")

pages = [
    "Overview",
    "Risk Analysis",
    "Insights",
    "Visualizations",
    "Predictions",
    "Details",
    "Raw Data",
]

for page_name in pages:
    is_active = st.session_state.current_page == page_name
    button_label = page_name
    if st.sidebar.button(button_label, key=f"nav_{page_name}", use_container_width=True):
        st.session_state.current_page = page_name
        st.rerun()

st.sidebar.markdown("---")

page = st.session_state.current_page

st.sidebar.header("Controls")

if episode_summary is not None and final_df is not None:
    st.sidebar.success("Data loaded")
    st.sidebar.write(f"{len(episode_summary)} episodes")
    st.sidebar.write(f"{len(final_df)} events")

st.sidebar.markdown("---")

if st.sidebar.button("Reload Data"):
    st.cache_data.clear()
    episode_summary, final_df = load_data()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.header("Filters")

risk_filter = st.sidebar.multiselect(
    "Risk Level",
    options=sorted(episode_summary["risk_level"].unique()),
    default=sorted(episode_summary["risk_level"].unique()),
)

cluster_filter = st.sidebar.multiselect(
    "Cluster",
    options=sorted([int(x) if x != -1 else x for x in episode_summary["cluster"].unique()]),
    default=sorted([int(x) if x != -1 else x for x in episode_summary["cluster"].unique()]),
)

# Apply filters
filtered = episode_summary[
    (episode_summary["risk_level"].isin(risk_filter)) &
    (episode_summary["cluster"].isin(cluster_filter))
]

st.sidebar.markdown("---")
st.sidebar.subheader("Summary")
st.sidebar.write(f"Showing {len(filtered)} of {len(episode_summary)} episodes")

high_risk = len(filtered[filtered["risk_level"] == "High Activity"])
if high_risk > 0:
    st.sidebar.write(f"High risk: {high_risk}")

main_col = st.columns([1])[0]

with main_col:
    # Overview
    if page == "Overview":
        st.header("Overview")
        st.subheader("What this project does")
        st.markdown("""
        - Loads earthquake records and groups related events into episodes.
        - Scores episodes by recent activity and patterns.
        - Provides charts, maps, and short model previews to explore aftershock behavior.
        """)

        st.markdown("---")

        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Episodes", len(filtered))
            st.caption("A group of related earthquakes")
        with col2:
            st.metric("Events", len(final_df))
            st.caption("Total earthquake records loaded")
        with col3:
            st.metric("Risk categories", len(filtered["risk_level"].unique()))
            st.caption("Shows activity levels for episodes")
        with col4:
            st.metric("Models", "6")
            st.caption("Prediction models available for preview")

        st.markdown("---")

        # Global map (use same helper as Visualizations to preserve appearance)
        st.subheader("Global map")
        st.caption("Map of sampled earthquake events. Use Details to inspect episodes.")
        try:
            st.plotly_chart(plot_map(final_df), use_container_width=True)
        except Exception as e:
            st.error(f"Error loading map: {str(e)}")

        st.markdown("---")

        # Activity distribution table with short explanations
        st.subheader("Activity distribution")
        risk_counts = filtered["risk_level"].value_counts()
        risk_df = pd.DataFrame({
            "Risk Level": risk_counts.index,
            "Count": risk_counts.values,
            "Percentage": (risk_counts.values / len(filtered) * 100).round(1)
        })
        st.dataframe(risk_df, use_container_width=True, hide_index=True)
        st.caption("Counts of episodes by activity level")

        st.markdown("---")

        # Small prediction preview (optional load)
        st.subheader("Prediction preview")
        st.caption("Small example showing model outputs for a selected episode. Enable to load models.")
        if st.checkbox("Show prediction preview (loads models)"):
            predictor = load_or_train_models()
            if predictor is None:
                st.error("Models not available")
            else:
                # choose a representative episode (highest activity)
                if len(filtered) > 0:
                    top_eid = filtered.sort_values("activity_score", ascending=False).iloc[0]["episode_id"]
                    episode_data = filtered[filtered["episode_id"] == top_eid]
                    if not episode_data.empty:
                        episode_features = episode_data.iloc[0].to_dict()
                        feature_cols = get_feature_columns()
                        features_dict = {col: episode_features.get(col, 0) for col in feature_cols}
                        preds = predictor.predict_all(features_dict)
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("Aftershock probability (24h)")
                            p = preds.get('aftershock_24h', {})
                            prob = p.get('probability', 0)
                            st.metric("Probability", f"{prob:.0%}")
                        with col2:
                            st.write("Predicted next magnitude")
                            m = preds.get('magnitude', {})
                            mag = m.get('magnitude', 'N/A')
                            st.metric("Magnitude", f"{mag}")
                        st.caption("Values are model outputs. Use Predictions page for full details.")

    # Risk Analysis
    elif page == "Risk Analysis":
        st.header("Risk Analysis")
        st.markdown("Shows activity levels and highlights episodes with higher activity.")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(plot_risk_bar(filtered), use_container_width=True)
        with col2:
            risk_counts = filtered["risk_level"].value_counts()
            st.dataframe(risk_counts.to_frame().rename(columns={"risk_level": "Count"}))

        st.markdown("---")
        st.subheader("Filter by risk level")
        selected_risk = st.selectbox("Select risk level", filtered["risk_level"].unique(), key="risk_level_selectbox")
        risk_filtered = filtered[filtered["risk_level"] == selected_risk]
        st.dataframe(risk_filtered[["episode_id", "event_count", "avg_mag", "activity_score", "risk_level"]], use_container_width=True)

    # Insights
    elif page == "Insights":
        st.header("Insights")
        st.markdown("Tools to spot patterns and trends across episodes and events.")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Event count trend")
            st.line_chart(filtered["event_count"].reset_index(drop=True))
            st.caption("Shows how many earthquakes occur in each episode. Higher count = more active episodes.")
        with col2:
            st.subheader("Activity score trend")
            st.line_chart(filtered["activity_score"].reset_index(drop=True))
            st.caption("Overall risk level for each episode. Combines frequency, density, magnitude, and distance.")

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Average magnitude trend")
            st.line_chart(filtered["avg_mag"].reset_index(drop=True))
            st.caption("Average strength of earthquakes per episode. Higher values indicate stronger seismic activity.")
        with col2:
            st.subheader("Average distance trend")
            st.line_chart(filtered["avg_distance"].reset_index(drop=True))
            st.caption("How spread out earthquakes are spatially. Larger distances mean events are more dispersed.")

    # Visualizations
    elif page == "Visualizations":
        st.header("Visualizations")
        st.markdown("A sequence of charts for exploring the dataset. Each section shows a chart and a short note.")
        st.markdown("---")

        # Magnitude distribution
        st.subheader("Magnitude distribution")
        st.caption("Distribution of earthquake magnitudes across events.")
        try:
            st.plotly_chart(plot_magnitude_hist(final_df), use_container_width=True)
        except Exception as e:
            st.error(f"Error rendering magnitude chart: {str(e)}")

        st.markdown("---")

        # Monthly trends
        st.subheader("Monthly event counts")
        st.caption("Number of earthquakes per month.")
        try:
            st.plotly_chart(plot_monthly_counts(final_df), use_container_width=True)
        except Exception as e:
            st.error(f"Error rendering monthly chart: {str(e)}")

        st.markdown("---")

        # Depth vs magnitude
        st.subheader("Depth vs magnitude")
        st.caption("Relationship between event depth and magnitude.")
        try:
            st.plotly_chart(plot_depth_vs_mag(final_df), use_container_width=True)
        except Exception as e:
            st.error(f"Error rendering depth vs magnitude chart: {str(e)}")

        st.markdown("---")

        # Rolling count
        st.subheader("7-day rolling event count")
        st.caption("Short-term activity as a rolling count over 7 days.")
        try:
            st.plotly_chart(plot_rolling_event_count(final_df), use_container_width=True)
        except Exception as e:
            st.error(f"Error rendering rolling count chart: {str(e)}")

        st.markdown("---")

        # Time gaps
        st.subheader("Time gap distribution")
        st.caption("Distribution of time gaps between consecutive events.")
        try:
            st.plotly_chart(plot_time_gap_hist(final_df), use_container_width=True)
        except Exception as e:
            st.error(f"Error rendering time gap chart: {str(e)}")

        st.markdown("---")

        # Decay curve
        st.subheader("Aftershock decay")
        st.caption("Average decay of aftershock rate following mainshocks.")
        try:
            st.plotly_chart(plot_decay_curve(final_df), use_container_width=True)
        except Exception as e:
            st.error(f"Error rendering decay chart: {str(e)}")

        st.markdown("---")

        # Episode spatial layout (select episode)
        st.subheader("Episode spatial layout")
        st.caption("Spatial layout for a selected episode.")
        try:
            selected_eid = st.selectbox("Episode ID", sorted(final_df["episode_id"].dropna().unique()), key="episode_constellation_selectbox")
            st.plotly_chart(plot_constellation_map(final_df, selected_eid), use_container_width=True)
        except Exception as e:
            st.error(f"Error rendering episode spatial layout: {str(e)}")

    # Predictions
    elif page == "Predictions":
        st.header("Predictions")
        st.markdown("Model-based estimates and short forecasts for selected episodes.")
        st.markdown("Select an episode to view model predictions based on its historical features.")

        predictor = load_or_train_models()
        if predictor is None:
            st.error("Could not load prediction models")
        else:
            selected_episode_id = st.selectbox("Episode ID", filtered["episode_id"].unique())
            episode_data = filtered[filtered["episode_id"] == selected_episode_id]
            if not episode_data.empty:
                episode_features = episode_data.iloc[0].to_dict()
                feature_cols = get_feature_columns()
                features_dict = {col: episode_features.get(col, 0) for col in feature_cols}
                predictions = predictor.predict_all(features_dict)

                st.markdown("---")
                st.subheader(f"Predictions for Episode {int(selected_episode_id)}")
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Events", int(episode_features.get('event_count', 0)))
                col2.metric("Avg magnitude", f"{episode_features.get('avg_mag', 0):.2f}")
                col3.metric("Activity score", f"{episode_features.get('activity_score', 0):.2f}")
                col4.metric("Current risk", episode_features.get('risk_level', 'Unknown'))

                st.markdown("---")
                st.subheader("Model predictions")
                col1, col2 = st.columns(2)
                with col1:
                    st.write("Aftershock probability (24h)")
                    pred = predictions['aftershock_24h']
                    if pred.get('prediction') != 'N/A':
                        st.metric("Prediction", pred['prediction'], delta=pred.get('confidence'))
                        st.progress(pred.get('probability', 0))
                    else:
                        st.write("Model training...")
                with col2:
                    st.write("Magnitude")
                    pred = predictions['magnitude']
                    if pred.get('magnitude') != 'N/A':
                        st.metric("Magnitude", pred['magnitude'])
                    else:
                        st.write("Model training...")

                col1, col2 = st.columns(2)
                with col1:
                    st.write("Time to next event")
                    pred = predictions['time_to_next']
                    if pred.get('hours') != 'N/A':
                        st.metric("Timeframe", pred.get('timeframe'))
                with col2:
                    st.write("Risk escalation")
                    pred = predictions['risk_escalation']
                    if pred.get('prediction') != 'UNKNOWN':
                        st.metric("Trend", pred.get('prediction'), delta=pred.get('confidence'))

                col1, col2 = st.columns(2)
                with col1:
                    st.write("7-day event count")
                    pred = predictions['event_count_7d']
                    if isinstance(pred.get('count'), int):
                        st.metric("Expected events", pred['count'])
                with col2:
                    st.write("Spatial location")
                    pred = predictions['spatial']
                    if isinstance(pred.get('cluster'), int):
                        cluster_name = f"Cluster {pred['cluster']}"
                        st.metric("Predicted cluster", cluster_name, delta=pred.get('confidence'))

                with st.expander("Model details"):
                    st.markdown("""
                    Six independent prediction models trained on historical episodes:
                    - Aftershock Probability: Binary classification for 24h window
                    - Magnitude: Regression for next event magnitude
                    - Time-to-Next: Hours until next earthquake
                    - Risk Escalation: Trend classification (increasing/stable/decreasing)
                    - Event Count: 7-day forecast
                    - Spatial: Geographic cluster prediction
                    """)

    # Details
    elif page == "Details":
        st.header("Details")
        st.markdown("Inspect computed metrics and the full event list for a selected episode.")
        selected_episode = st.selectbox("Episode ID", filtered["episode_id"].unique(), key="episode_details_selectbox")
        episode_data = filtered[filtered["episode_id"] == selected_episode]
        if not episode_data.empty:
            col1, col2, col3 = st.columns(3)
            col1.metric("Events", int(episode_data["event_count"].values[0]))
            col2.metric("Max magnitude", round(episode_data["max_mag"].values[0], 2))
            col3.metric("Activity score", round(episode_data["activity_score"].values[0], 3))
            st.markdown("---")
            st.write("Full episode data")
            st.dataframe(episode_data, use_container_width=True)

    # Raw Data
    elif page == "Raw Data":
        st.header("Raw Data")
        st.markdown("Browse and download the filtered episode table and related fields.")
        csv_data = filtered.to_csv(index=False)
        st.download_button(label="Download data (CSV)", data=csv_data, file_name="earthquake_analysis.csv", mime="text/csv")
        st.markdown("---")
        st.dataframe(filtered, use_container_width=True)

# FOOTER
st.markdown("---")
footer_text = f"""
<div style='text-align: center; color: #666; padding: 20px; font-size: 0.9em;'>
    <p>Earthquake Aftershock Analysis</p>
    <p style='font-size: 0.85em; color: #888;'>{len(episode_summary)} episodes | {len(final_df)} events | Updated {pd.Timestamp.now().strftime('%Y-%m-%d')}</p>
</div>
"""
st.markdown(footer_text, unsafe_allow_html=True)
