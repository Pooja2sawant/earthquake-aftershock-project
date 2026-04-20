# Command Reference

## Core Commands

**Process data:**
```bash
python process_data.py
```

**Run dashboard:**
```bash
streamlit run app.py
```

Opens at http://localhost:8501

## Options

**Different port:**
```bash
streamlit run app.py --server.port 8502
```

**Debug logging:**
```bash
streamlit run app.py --logger.level=debug
```

**Clear cached data:**
```bash
streamlit cache clear
```

## Data Inspection

**Check processed data exists:**
```bash
python -c "import pandas as pd; df=pd.read_csv('data/processed/episode_summary.csv'); print('Episodes:', len(df))"
```

**Show dataset info:**
```bash
python -c "import pandas as pd; df=pd.read_csv('data/processed/final_earthquake_data.csv'); print(df.info()); print('Shape:', df.shape)"
```

**List files:**

Windows:
```bash
dir data
dir model
```

Linux/Mac:
```bash
ls -la data/
ls -la model/
```

## Environment

**Check Python:**
```bash
python --version
```

Requires 3.8+

**Install requirements:**
```bash
pip install -r requirements.txt
```

**List packages:**
```bash
pip list
```

**Upgrade packages:**
```bash
pip install --upgrade -r requirements.txt
```

## Troubleshooting

**Reinstall dependencies:**
```bash
pip install -r requirements.txt
```

**Regenerate data:**
```bash
python process_data.py
```

**Use different port (Windows):**
```bash
netstat -ano | findstr :8501
taskkill /PID <PID> /F
```

**Use different port (Linux/Mac):**
```bash
lsof -i :8501
kill -9 <PID>
```

Then run:
```bash
streamlit run app.py --server.port 8502
```
```

### Dashboard Slow - Restart

```bash
streamlit cache clear
streamlit run app.py
```

## Common Workflows

### First Time Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Process data (generates outputs)
python process_data.py

# 3. Wait for completion
# You'll see: "Processing complete"

# 4. Launch dashboard
streamlit run app.py

# 5. Browser opens to http://localhost:8501
```

### Update with New Data

```bash
# 1. Replace data/raw/query.csv with new data
# 2. Reprocess
python process_data.py

# 3. Refresh dashboard (auto-detects changes)
# Or restart: Ctrl+C, then streamlit run app.py
```

### Customize & Test

```bash
# 1. Edit configuration
vim process_data.py         # Or use your editor
vim src/analyzer.py

# 2. Reprocess with changes
python process_data.py

# 3. Dashboard auto-reloads (watch terminal for changes)
# 4. Refresh browser to see updates
```

### Export Data

```bash
# 1. Launch dashboard
streamlit run app.py

# 2. Use "Raw Data" tab
# 3. Apply filters if desired
# 4. Click "Download Filtered Data (CSV)"
# 5. File saves to Downloads/

# Or export via Python
python -c "import pandas as pd; df=pd.read_csv('data/processed/final_earthquake_data.csv'); df.to_csv('my_export.csv', index=False)"
```

## Configuration Changes

### Modify Episode Detection Window

Edit `process_data.py`:
```python
def get_radius_time(mag):
    if mag >= 7.0:
        return 150, 30   # Change: (radius_km, days_window)
    elif mag >= 6.0:
        return 100, 14
    else:
        return 50, 7
```

Then reprocess: `python process_data.py`

### Adjust Risk Thresholds

Edit `src/analyzer.py`:
```python
if score > 0.7:
    return "High Activity"
elif score > 0.4:
    return "Moderate Activity"
else:
    return "Low Activity"
```

Then reprocess: `python process_data.py`

### Change Dashboard Port

Edit `app.py` or use command line:
```bash
streamlit run app.py --server.port 8502
```

## File Locations

| Item | Path |
|------|------|
| Raw data | `data/raw/query.csv` |
| Processed data | `data/processed/episode_summary.csv` |
| Full events | `data/processed/final_earthquake_data.csv` |
| Models | `model/anomaly_model.pkl`, `model/dbscan_model.pkl` |
| App | `app.py` |
| Data pipeline | `process_data.py` |
| Analysis module | `src/analyzer.py` |
| Visualization module | `src/visuals.py` |

## URLs

| Name | URL |
|------|-----|
| Dashboard (local) | http://localhost:8501 |
| Dashboard (custom port) | http://localhost:8502 (or your port) |
| Dashboard (network) | http://\<your-ip\>:8501 (check terminal for IP) |

## Performance Tips

- Filter data in sidebar to reduce displayed episodes
- First load takes 2-3 seconds (normal)
- Subsequent loads are instant (cached)
- Close other applications to free memory
- Restart dashboard if very slow

## Common Parameters

| Setting | Default | Where | Notes |
|---------|---------|-------|-------|
| Episode radius (mag 5-6) | 50 km | `process_data.py` | Adjust for larger/smaller regions |
| Episode window (mag 5-6) | 7 days | `process_data.py` | Adjust for different time periods |
| DBSCAN eps | 100 km | `src/analyzer.py` | Distance for clustering |
| Isolation Forest contamination | 0.1 | `src/analyzer.py` | Fraction of anomalies expected |
| High risk threshold | 0.7 | `src/analyzer.py` | Activity score cutoff |
| Dashboard port | 8501 | Command line | Use --server.port to change |
# Documentation/
#   ├── README.md                ← Start here
#   ├── QUICKSTART.md            ← 2-min guide
#   ├── SETUP.md                 ← Technical guide
#   ├── IMPLEMENTATION.md        ← What was built
#   └── COMMANDS.md              ← This file


# ═══════════════════════════════════════════════════════════════
# 📝 NOTES
# ═══════════════════════════════════════════════════════════════

# Default Streamlit behavior:
# - Auto-reloads on Python file changes
# - Caches data after first load
# - Requires Python 3.8+
# - Works in all modern browsers

# Data processing takes ~1-2 minutes on first run
# Contains ~17,890 earthquake records
# Generates ~1,887 episodes

# For Windows users:
# - Use PowerShell or Command Prompt
# - Run from project root directory
# - Use forward slashes in paths OR double backslashes

# For Mac/Linux users:
# - Use Terminal
# - Same commands as above
# - May need 'python3' instead of 'python'


# ═══════════════════════════════════════════════════════════════
# 🚀 QUICK START (COPY-PASTE)
# ═══════════════════════════════════════════════════════════════

# Windows PowerShell:
cd "c:\Users\Anand\OneDrive\Desktop\SAKSHI\AICW\earthquake-aftershock-project"
streamlit run app.py

# That's it! Browser opens automatically at http://localhost:8501
