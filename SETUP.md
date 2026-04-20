# Setup Guide

## Overview

This system processes earthquake data from USGS, identifies aftershock sequences, clusters them spatially, and provides a dashboard for exploration. The pipeline generates processed data files and trained ML models from raw earthquake records.

## Architecture

**Data Processing** (`process_data.py`) - Loads raw data, identifies mainshocks and aftershocks, performs DBSCAN clustering and anomaly detection, computes risk scores.

**Analysis Engine** (`src/analyzer.py`) - Calculates episode features and composite risk scores using weighted factors (35% density, 25% frequency, 20% magnitude, 20% distance).

**Visualizations** (`src/visuals.py`) - Renders interactive Plotly charts for trend analysis and spatial exploration.

**Dashboard** (`app.py`) - Streamlit web interface with 7 tabs for data filtering and exploration.

## Prerequisites

- Python 3.8+
- pip

## Installation

```bash
pip install -r requirements.txt
```

Installs: streamlit, pandas, numpy, plotly, scikit-learn, joblib

## Processing Data

Run the pipeline to generate processed files:

```bash
python process_data.py
```

This:
- Loads and validates raw data
- Applies quality flags
- Extracts temporal features
- Calculates haversine distances
- Identifies aftershock episodes (7-30 day window based on magnitude)
- Runs DBSCAN clustering (eps=100km, min_samples=3)
- Detects anomalies with Isolation Forest
- Computes risk scores
- Outputs episode summary and full event dataset
- Saves models for inference

Outputs:
```
data/processed/
  episode_summary.csv (1,887 episodes)
  final_earthquake_data.csv (64,872 events)
model/
  anomaly_model.pkl
  dbscan_model.pkl
```

Runtime: 30-60 seconds

## Running the Dashboard

```bash
streamlit run app.py
```

Opens at http://localhost:8501

## Tabs Overview

**Overview** - Summary stats and global map

**Risk Analysis** - Risk distribution with filtering options

**Insights** - Event counts, magnitude, activity trends over time

**Visualizations** - 8 chart types (magnitude, monthly trends, depth, rolling counts, time gaps, decay, spatial layout, global map)

**Details** - Full episode metrics and event history

**Predictions** - Sample predictions from trained models

**Raw Data** - Download filtered results or browse all records

## Configuration

### Episode Detection

Episodes are defined by a mainshock (magnitude ≥ 5.0) with time/distance windows:

```python
def get_radius_time(mag):
    if mag >= 7.0:
        return 150, 30   # 150km radius, 30 day window
    elif mag >= 6.0:
        return 100, 14
    else:
        return 50, 7
```

Modify in `process_data.py` to change episode boundaries.

### Risk Scoring

Risk is calculated from 4 factors:

```python
activity_score = (
    0.35 * density +      # Events per hour
    0.25 * frequency +    # Total count
    0.20 * magnitude +    # Max magnitude
    0.20 * spread         # Spatial dispersion
)
```

Risk tiers:
- High: score > 0.7
- Moderate: 0.4 ≤ score ≤ 0.7
- Low: score < 0.4

Edit in `src/analyzer.py` to adjust weights.

### Dashboard Caching

Streamlit caches data and models to avoid reprocessing. Force a refresh:

```bash
streamlit cache clear
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Processed data not found | Run `python process_data.py` and wait for completion |
| Charts not showing | Verify `data/processed/final_earthquake_data.csv` exists |
| Slow first load | Expected (2-3 sec). Subsequent loads are instant. |
| Port 8501 in use | Use `streamlit run app.py --server.port 8502` |
| Missing packages | Run `pip install -r requirements.txt` |

## Performance Notes

**Processing time:** 30-60 seconds for full dataset

**Dashboard load:** 2-3 seconds first tab, instant after caching

**Memory:** 32GB for full dataset. For lower-spec machines:
- Process data in chunks (edit `process_data.py`)
- Filter by time period (remove old events)
- Disable Isolation Forest anomaly detection (optional)

## Architecture Details

### DBSCAN Clustering Parameters

Located in `src/analyzer.py`:
- `eps=100`: Points within 100km considered neighbors
- `min_samples=3`: Minimum 3 events to form cluster
- Metric: Haversine distance (great-circle distance on Earth)

Adjust `eps` based on tectonic zone to capture local aftershock patterns.

### Isolation Forest Configuration

Located in `src/analyzer.py`:
- `contamination=0.1`: Expect ~10% anomalous episodes
- `random_state=42`: Reproducible results

Lower contamination if too many episodes flagged as anomalies; increase to catch more outliers.

### Feature Engineering

12+ features computed per episode:
- `event_count`: Total earthquakes
- `avg_mag`, `max_mag`: Magnitude statistics
- `avg_distance`: Mean distance from mainshock
- `event_density`: Events per hour
- `mag_range`: Max - min magnitude
- Temporal features: Days since mainshock, mean time gaps
- Risk components used in scoring

## Learning Resources

### Earthquake Seismology

- Omori's Law: Aftershock frequency decays exponentially f(t) = k / (c + t)^p
- Gutenberg-Richter relation: log₁₀(N) = a - b·m (frequency vs magnitude)
- Both relationships are analyzed and visualized in the system

### Machine Learning Concepts

- DBSCAN: Density-based clustering, groups spatially-close episodes
- Isolation Forest: Anomaly detection by random partitioning
- Risk scoring: Weighted combination of multiple independent measures
