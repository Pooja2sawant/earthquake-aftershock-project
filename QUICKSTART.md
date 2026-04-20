# Quick Start Guide

## Initial Setup (2 minutes)

If you've already run `process_data.py`, skip to "Launch Dashboard".

```bash
# Install dependencies
pip install -r requirements.txt

# Process earthquake data
python process_data.py

# Launch dashboard
streamlit run app.py
```

Opens at `http://localhost:8501`

## Processing Results

After running the data pipeline:

| Metric | Value |
|--------|-------|
| Episodes | 1,887 |
| Total events | 64,872 |
| Clusters | 7 |
| High activity | 2 |
| Moderate activity | 11 |
| Low activity | 1,874 |

## Dashboard Tabs

1. **Overview** - Summary metrics and world map
2. **Risk Analysis** - Risk distribution with filtering
3. **Insights** - Temporal and spatial trends
4. **Visualizations** - 8 interactive charts
5. **Details** - Per-episode breakdown
6. **Predictions** - Sample model forecasts
7. **Raw Data** - Download or browse records

## Common Tasks

### Filter by Risk Level

1. Open **Risk Analysis** tab
2. Use sidebar dropdown to select risk level
3. Table updates to show matching episodes

### View Episode Details

1. Go to **Details** tab
2. Select episode from dropdown
3. View all computed metrics and event history

### Analyze Spatial Distribution

1. Open **Visualizations** tab
2. Select "Episode Spatial Layout" chart
3. Choose episode from dropdown
4. Hover over points for details

### Export Data

1. Go to **Raw Data** tab
2. Apply filters if needed
3. Click "Download Filtered Data (CSV)"

## Output Files

After processing:

```
data/processed/
├── episode_summary.csv (1,887 rows × 15 columns)
└── final_earthquake_data.csv (64,872 rows × 40+ columns)

model/
├── anomaly_model.pkl
└── dbscan_model.pkl
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Processed data not found | Run `python process_data.py` |
| Charts not showing | Refresh browser |
| App slow | Use sidebar filters to reduce data |
| Port 8501 in use | Run `streamlit run app.py --server.port 8502` |
| Missing packages | Run `pip install -r requirements.txt` |

| Metric | Meaning |
|--------|---------|
| **Event Count** | Total earthquakes in episode |
| **Avg Magnitude** | Mean earthquake strength |
| **Max Magnitude** | Strongest event in episode |
| **Activity Score** | Risk composite (0-1 scale, higher = more risky) |
| **Cluster ID** | Grouping of similar episodes (-1 = anomaly) |
| **Risk Level** | Low/Moderate/High Activity classification |

## Advanced: Re-process Data

If raw data is updated:

```bash
# Re-run pipeline
python process_data.py

# Refresh dashboard (auto-reloads)
# Or restart: Ctrl+C, then streamlit run app.py
```

## Next Steps

- Read [SETUP.md](SETUP.md) for full technical documentation
- Read [IMPLEMENTATION.md](IMPLEMENTATION.md) for architecture details
- Adjust configuration in `process_data.py` to customize episode detection parameters
- Edit `src/analyzer.py` to modify risk scoring weights

### Start With:
1. **Overview** → Get summary statistics
2. **Risk Analysis** → See high-risk episodes
3. **Visualizations** → Explore patterns
4. **Details** → Deep dive into episodes

### Then Explore:
- Filter different risk levels
- Compare clusters
- Analyze temporal trends
- Export interesting findings

---

## ✨ Key Features

- **1,887 analyzed episodes** of earthquake activity
- **Multi-dimensional clustering** (7 primary clusters)
- **Risk scoring** based on activity + magnitude + density
- **Interactive visualizations** for exploration
- **Spatial analysis** with constellation maps
- **Time-series patterns** showing decay rates
- **Download capability** for further analysis

---

**Ready to explore? Run:**
```bash
streamlit run app.py
```

The dashboard will open automatically! 🌍
