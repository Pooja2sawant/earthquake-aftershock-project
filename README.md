# **🌍 EARTHQUAKE AFTERSHOCK ANALYSIS AND PREDICTION SYSTEM USING MACHINE LEARNING**

Dashboard for analyzing earthquake aftershock patterns from USGS data. Processes raw seismic records, identifies aftershock sequences, applies spatial clustering, and provides an interactive web interface for exploration and analysis.

## Overview

This system takes 17,890 earthquake records and identifies 1,887 distinct aftershock episodes across 7 spatial clusters. Includes risk scoring, visualization tools, and 6 machine learning models for predicting earthquake patterns.

**Dataset summary:**
- 17,890 earthquake events processed
- 1,887 episodes identified
- 64,872 total events in episodes
- 7 spatial clusters
- Risk tiers: Low (1,874), Moderate (11), High (2)

## Quick Start

**Process data first:**

```bash
python process_data.py
```

This generates processed CSV files and trained models in `data/processed/` and `model/`.

**Run the dashboard:**

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

## Dashboard Sections

**Overview** - Summary statistics and global map of all earthquake locations

**Risk Analysis** - Risk distribution chart and per-episode breakdown with filtering

**Insights** - Trend analysis (event counts, activity, magnitude, distance patterns)

**Visualizations** - 8 interactive charts: magnitude distribution, monthly trends, depth vs magnitude, 7-day rolling counts, time gaps between events, aftershock decay curves, episode spatial layout, global map

**Predictions** - 6 model predictions per episode: aftershock probability (24h), next event magnitude, time to next event, risk escalation, 7-day event count, geographic cluster prediction

**Details** - Per-episode deep dive with full metrics

**Raw Data** - Download filtered results as CSV, browse all records

## Project Structure

```
app.py                            # Streamlit dashboard
process_data.py                   # Data pipeline
requirements.txt
data/
  raw/query.csv                   # Raw USGS data
  processed/
    episode_summary.csv           # Processed episodes (1,887 rows)
    final_earthquake_data.csv     # Full events (64,872 rows)
model/
  anomaly_model.pkl               # Isolation Forest model
  dbscan_model.pkl                # DBSCAN clustering model
  predictions/                    # Trained prediction models
src/
  analyzer.py                     # Risk scoring engine
  visuals.py                      # Chart rendering
  feature_engineering.py          # Feature generation
  prediction_models.py            # Prediction models
```

## Installation

```bash
pip install -r requirements.txt
```

Required packages:
- streamlit
- pandas, numpy
- scikit-learn
- matplotlib, plotly
- joblib

## Technical Details

### Data Processing (process_data.py)

- Loads USGS earthquake data from CSV
- Filters by magnitude type (mw, ml, mb, mww, mwr), network (us), status (reviewed)
- Identifies mainshocks as magnitude >= 5.0
- Groups events into episodes based on spatial/temporal proximity
- Calculates time-based features (days since previous event, rolling counts)
- Applies quality flags (gap, RMS, distance)
- Performs DBSCAN clustering on episode characteristics
- Detects anomalies with Isolation Forest
- Computes composite risk scores

**Episode Detection Parameters:**
- M7.0+: 150km radius, 30-day window
- M6.0-6.9: 100km radius, 14-day window
- M5.0-5.9: 50km radius, 7-day window

### Analysis Engine (src/analyzer.py)

Computes:
- Event count and magnitude statistics per episode
- Average distance and depth
- Event density and magnitude range
- DBSCAN clustering (eps=0.8, min_samples=3)
- Isolation Forest anomaly detection (contamination=0.1)
- Risk scores from weighted features:
  - 35% event density
  - 25% event frequency
  - 20% geographic spread
  - 20% magnitude

### Prediction Models (src/prediction_models.py)

Six random forest models trained on episode data:
- Aftershock probability (24h) - binary classifier
- Next magnitude - regression model
- Time to next event - regression model
- Risk escalation - multi-class classifier
- Event count (7-day) - regression model
- Spatial location - cluster classifier

All models normalized with StandardScaler. Features include lagged values, trends, velocity metrics, and spatial characteristics.

### Dashboard (app.py, src/visuals.py)

- 7 tabbed interface using Streamlit
- 10+ interactive Plotly visualizations
- Real-time filtering by risk level and cluster
- CSV export functionality
- Color-coded tables by risk category

## Configuration

**To adjust episode detection parameters:**
Edit `process_data.py`, function `get_radius_time()`:
```python
def get_radius_time(mag):
    if mag >= 7:
        return 150, 30   # (radius_km, days_window)
```

**To change risk thresholds:**
Edit `src/analyzer.py`, function `risk_label()`:
```python
if score > 0.7:
    return "High Activity"
elif score > 0.4:
    return "Moderate Activity"
else:
    return "Low Activity"
```

**To modify ML models:**
Edit `src/prediction_models.py` parameters in the Random Forest initialization:
- `n_estimators`: number of trees
- `max_depth`: tree depth
- `min_samples_split`: minimum samples to split a node

## Troubleshooting

**Port in use:**
```bash
streamlit run app.py --server.port 8502
```

**Clear cache:**
```bash
streamlit cache clear
```

**Regenerate processed data:**
```bash
python process_data.py
```

**Check environment:**
```bash
python --version
pip list
python -m py_compile app.py
```

## Notes

- All timestamps stored and processed in UTC
- Distances calculated using Haversine formula (km)
- Data loading cached for performance
- First dashboard load (2-3 seconds) while models load
- Subsequent views cached unless data regenerated

## File List

| File | Lines | Purpose |
|------|-------|---------|
| app.py | 800+ | Streamlit dashboard with 7 tabs |
| process_data.py | 250+ | Data processing pipeline |
| src/analyzer.py | 150+ | Risk calculation and clustering |
| src/visuals.py | 300+ | Plotly chart functions |
| src/feature_engineering.py | 200+ | Feature creation for ML |
| src/prediction_models.py | 350+ | Random Forest models |
| requirements.txt | 7 | Python dependencies |

## Next Steps

1. Install dependencies: `pip install -r requirements.txt`
2. Process data: `python process_data.py`
3. Start dashboard: `streamlit run app.py`
4. Customize configuration as needed
5. Export data for external analysis if needed
