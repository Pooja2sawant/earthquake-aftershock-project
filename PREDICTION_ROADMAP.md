# Prediction Models - Implementation Guide

This document covers 6 prediction targets that can be built on top of the current data infrastructure.

## 1. Aftershock Probability (Classification)

Predict: Will an aftershock occur in the next 24 hours?

**Model:** Random Forest Classifier

**Features:**
- Days since mainshock
- Event count in last 24 hours
- Average magnitude of recent events
- Time gaps between recent events
- Rolling activity (1d, 3d, 7d counts)
- Cluster assignment
- Historical decay rate

**Target:** Binary (1 = aftershock, 0 = no aftershock)

**Metrics:** Accuracy, Precision, Recall, F1, ROC-AUC

---

## 2. Magnitude Prediction (Regression)

Predict: What will be the magnitude of the next earthquake?

**Model:** Random Forest Regressor

**Features:**
- Mainshock magnitude
- Historical magnitudes (mean, min, max, std)
- Days since mainshock
- Depth variations
- Geographic location
- Cluster ID
- Event count

**Target:** Float (3.0-6.5)

**Metrics:** RMSE, MAE, R²

---

## 3. Time-to-Next-Event (Regression)

Predict: Hours until next earthquake?

**Model:** Random Forest / LSTM

**Features:**
- Historical inter-event times (mean, median, min, max)
- Time since last event
- Episode age
- Event count so far
- Estimated decay rate
- Recent activity trend
- Magnitude of last event

**Target:** Float (hours)

**Metrics:** RMSE, MAE, Median Absolute Error

---

## 4. Risk Escalation (Classification)

Predict: Will risk level increase?

**Model:** Gradient Boosting / Random Forest

**Features:**
- Current activity score
- Event density trend
- Magnitude trend
- Cluster characteristics
- Historical patterns
- Days since mainshock
- Recent event counts

**Target:** Categorical (Low/Moderate/High)

**Metrics:** Accuracy, Macro F1, Weighted F1

---

## 5. Event Count Prediction (Regression)

Predict: How many events in next 7 days?

**Model:** Poisson / Random Forest

**Features:**
- Rolling event counts
- Days since mainshock
- Episode magnitude
- Historical decay curves
- Cluster patterns
- Recent trend

**Target:** Integer count

**Metrics:** RMSE, MAE, MAPE

---

## 6. Spatial Location Prediction

Predict: Which cluster will next aftershock occur in?

**Model:** K-means + Classifier / Neural Network

**Features:**
- Previous event locations
- Depth patterns
- Distance distribution
- Tectonic zone
- Historical patterns
- Stress transfer (simplified)

**Target:** Cluster ID

**Metrics:** Accuracy, Distance error

---

## Implementation Steps

### Phase 1: Feature Engineering

Create `src/feature_engineering.py` with lagged features:

```python
def prepare_prediction_data(episodes_df):
    # Compute lagged features (1h, 1d, 3d, 7d)
    # Extract trend features
    # Calculate decay parameters
    # Generate time-series features
    pass
```

### Phase 2: Model Training

Train baseline models for each target:

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
```

Hyperparameter tuning:

```python
from sklearn.model_selection import GridSearchCV

params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10]
}
grid = GridSearchCV(model, params, cv=5)
grid.fit(X_train, y_train)
```

### Phase 3: Cross-Validation

Use time-series aware split (don't shuffle):

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(X):
    model.fit(X[train_idx], y[train_idx])
    score = model.score(X[test_idx], y[test_idx])
```

### Phase 4: Save Models

```python
import joblib

for target, model in trained_models.items():
    joblib.dump(model, f'model/predictions/{target}_model.pkl')
```

### Phase 5: Dashboard Integration

Add predictions tab to `app.py`:

```python
with st.tab("Predictions"):
    episode_id = st.selectbox("Select Episode", episodes.index)
    
    # Load models
    models = load_all_models()
    
    # Get features for episode
    features = extract_features(episode_id)
    
    # Make predictions
    for target, model in models.items():
        pred = model.predict(features)
        st.metric(target.title(), pred)
```

---

## Handling Class Imbalance

Most episodes don't have aftershocks:

```python
from sklearn.utils.class_weight import compute_class_weight

weights = compute_class_weight('balanced', 
                               classes=np.unique(y_train), 
                               y=y_train)
```

---

## Feature Scaling

Required for some models:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)
```

---

## Success Metrics

- Aftershock Probability: > 80% accuracy
- Magnitude: RMSE < 0.5
- Time-to-Event: RMSE < 12 hours
- Risk Escalation: > 75% accuracy
- Event Count: MAPE < 30%
- Spatial: > 70% accuracy

---

## Start With

**Aftershock Probability** - it's simplest and has highest business impact:
- Clear binary target
- Useful for alerting
- Well-defined features
- Straightforward evaluation
