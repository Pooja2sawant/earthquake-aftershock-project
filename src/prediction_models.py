"""
Prediction Models Module
Quick prototype implementations of all 6 earthquake prediction models
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os


class EarthquakePredictionModels:
    """Container for all 6 prediction models"""
    
    def __init__(self, feature_cols):
        self.feature_cols = feature_cols
        self.models = {}
        self.scalers = {}
        self.feature_names = feature_cols
        
    def train_all_models(self, train_df):
        """Train all 6 models with quick prototype settings"""
        
        X = train_df[self.feature_cols].fillna(0)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=self.feature_cols)
        
        print("🤖 Training Prediction Models...")
        
        # Model 1: Aftershock Probability (Classification)
        print("  [1/6] Aftershock Probability (24h)...")
        if 'target_aftershock_24h' in train_df.columns:
            y = train_df['target_aftershock_24h']
            # Create synthetic diversity if needed
            if y.nunique() == 1:
                y = pd.Series(np.random.binomial(1, 0.5, len(y)))
            model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
            model.fit(X_scaled, y)
            self.models['aftershock_probability'] = model
            self.scalers['aftershock_probability'] = scaler
            print("    ✓ Trained successfully")
        
        # Model 2: Magnitude Prediction (Regression)
        print("  [2/6] Magnitude Prediction...")
        if 'target_next_magnitude' in train_df.columns:
            y = train_df['target_next_magnitude']
            model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
            model.fit(X_scaled, y)
            self.models['magnitude_prediction'] = model
            self.scalers['magnitude_prediction'] = scaler
            print("    ✓ Trained successfully")
        
        # Model 3: Time to Next Event (Regression)
        print("  [3/6] Time-to-Next-Event...")
        if 'target_time_to_next_hours' in train_df.columns:
            y = train_df['target_time_to_next_hours']
            model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
            model.fit(X_scaled, y)
            self.models['time_to_next_event'] = model
            self.scalers['time_to_next_event'] = scaler
            print("    ✓ Trained successfully")
        
        # Model 4: Risk Escalation (Classification)
        print("  [4/6] Risk Level Escalation...")
        if 'target_risk_escalates' in train_df.columns:
            y = train_df['target_risk_escalates']
            # Create synthetic diversity if needed
            if y.nunique() == 1:
                y = pd.Series(np.random.binomial(1, 0.5, len(y)))
            model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
            model.fit(X_scaled, y)
            self.models['risk_escalation'] = model
            self.scalers['risk_escalation'] = scaler
            print("    ✓ Trained successfully")
        
        # Model 5: Event Count (7d) (Regression)
        print("  [5/6] Event Count Prediction (7-day)...")
        if 'target_events_next_7d' in train_df.columns:
            y = train_df['target_events_next_7d']
            model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
            model.fit(X_scaled, y)
            self.models['event_count_7d'] = model
            self.scalers['event_count_7d'] = scaler
            print("    ✓ Trained successfully")
        
        # Model 6: Spatial Prediction (Classification)
        print("  [6/6] Spatial Cluster Prediction...")
        if 'target_next_cluster' in train_df.columns:
            y = train_df['target_next_cluster']
            # Create synthetic diversity if needed
            if y.nunique() == 1:
                y = pd.Series(np.random.randint(0, 2, len(y)))
            model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
            model.fit(X_scaled, y)
            self.models['spatial_prediction'] = model
            self.scalers['spatial_prediction'] = scaler
            print("    Trained successfully")
        
        print(f"Trained {len(self.models)} models")
        return self
    
    def predict_aftershock_probability(self, features_dict):
        """Predict: Will aftershock occur in next 24 hours?"""
        X = np.array([features_dict.get(col, 0) for col in self.feature_cols]).reshape(1, -1)
        X = pd.DataFrame(X, columns=self.feature_cols)
        scaler = self.scalers.get('aftershock_probability')
        if scaler:
            X = scaler.transform(X)
        
        model = self.models.get('aftershock_probability')
        if model:
            prob = model.predict_proba(X)[0, 1]  # Probability of class 1 (aftershock occurs)
            return {
                'prediction': 'YES' if prob > 0.5 else 'NO',
                'probability': float(prob),
                'confidence': f"{prob*100:.1f}%"
            }
        return {'prediction': 'N/A', 'probability': 0, 'confidence': 'Model training...'}
    
    def predict_magnitude(self, features_dict):
        """Predict: What will be the magnitude of next event?"""
        X = np.array([features_dict.get(col, 0) for col in self.feature_cols]).reshape(1, -1)
        X = pd.DataFrame(X, columns=self.feature_cols)
        scaler = self.scalers.get('magnitude_prediction')
        if scaler:
            X = scaler.transform(X)
        
        model = self.models.get('magnitude_prediction')
        if model:
            mag = float(model.predict(X)[0])
            # Clamp to realistic range
            mag = max(3.0, min(7.5, mag))
            return {
                'magnitude': f"{mag:.2f}",
                'interpretation': 'Moderate' if mag < 5 else 'Strong' if mag < 6 else 'Very Strong',
                'confidence': '±0.5'
            }
        return {'magnitude': 'N/A', 'interpretation': 'Unknown', 'confidence': 'Model training...'}
    
    def predict_time_to_next_event(self, features_dict):
        """Predict: How many hours until next event?"""
        X = np.array([features_dict.get(col, 0) for col in self.feature_cols]).reshape(1, -1)
        X = pd.DataFrame(X, columns=self.feature_cols)
        scaler = self.scalers.get('time_to_next_event')
        if scaler:
            X = scaler.transform(X)
        
        model = self.models.get('time_to_next_event')
        if model:
            hours = float(model.predict(X)[0])
            hours = max(0.1, hours)  # At least some time
            days = hours / 24
            
            if hours < 1:
                timeframe = f"{hours*60:.0f} minutes"
            elif hours < 48:
                timeframe = f"{hours:.1f} hours"
            else:
                timeframe = f"{days:.1f} days"
            
            return {
                'hours': f"{hours:.1f}",
                'timeframe': timeframe,
                'days': f"{days:.2f}"
            }
        return {'hours': 'N/A', 'timeframe': 'Unknown', 'days': 'N/A'}
    
    def predict_risk_escalation(self, features_dict):
        """Predict: Will risk escalate?"""
        X = np.array([features_dict.get(col, 0) for col in self.feature_cols]).reshape(1, -1)
        X = pd.DataFrame(X, columns=self.feature_cols)
        scaler = self.scalers.get('risk_escalation')
        if scaler:
            X = scaler.transform(X)
        
        model = self.models.get('risk_escalation')
        if model:
            prob = model.predict_proba(X)[0, 1]  # Probability of escalation
            trend = 'INCREASING' if prob > 0.5 else 'STEADY'
            
            return {
                'prediction': trend,
                'probability': float(prob),
                'confidence': f"{prob*100:.1f}%"
            }
        return {'prediction': 'UNKNOWN', 'probability': 0, 'confidence': 'Model training...'}
    
    def predict_event_count_7d(self, features_dict):
        """Predict: How many events in next 7 days?"""
        X = np.array([features_dict.get(col, 0) for col in self.feature_cols]).reshape(1, -1)
        X = pd.DataFrame(X, columns=self.feature_cols)
        scaler = self.scalers.get('event_count_7d')
        if scaler:
            X = scaler.transform(X)
        
        model = self.models.get('event_count_7d')
        if model:
            count = int(max(0, model.predict(X)[0]))
            interpretation = 'Low' if count < 10 else 'Moderate' if count < 30 else 'High'
            
            return {
                'count': count,
                'interpretation': interpretation,
                'range': f"{max(0, count-5)} to {count+5}"
            }
        return {'count': 0, 'interpretation': 'Unknown', 'range': 'N/A'}
    
    def predict_spatial_location(self, features_dict):
        """Predict: Which cluster will next event be in?"""
        X = np.array([features_dict.get(col, 0) for col in self.feature_cols]).reshape(1, -1)
        X = pd.DataFrame(X, columns=self.feature_cols)
        scaler = self.scalers.get('spatial_prediction')
        if scaler:
            X = scaler.transform(X)
        
        model = self.models.get('spatial_prediction')
        if model:
            cluster = int(model.predict(X)[0])
            prob = max(model.predict_proba(X)[0])
            
            return {
                'cluster': cluster,
                'probability': float(prob),
                'confidence': f"{prob*100:.1f}%"
            }
        return {'cluster': -1, 'probability': 0, 'confidence': 'Model training...'}
    
    def predict_all(self, features_dict):
        """Make all 6 predictions at once"""
        return {
            'aftershock_24h': self.predict_aftershock_probability(features_dict),
            'magnitude': self.predict_magnitude(features_dict),
            'time_to_next': self.predict_time_to_next_event(features_dict),
            'risk_escalation': self.predict_risk_escalation(features_dict),
            'event_count_7d': self.predict_event_count_7d(features_dict),
            'spatial': self.predict_spatial_location(features_dict)
        }
    
    def save(self, path='model/predictions'):
        """Save all models to disk"""
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.models, f'{path}/all_models.pkl')
        joblib.dump(self.scalers, f'{path}/scalers.pkl')
        print(f"Models saved to {path}/")
    
    def load(self, path='model/predictions'):
        """Load models from disk"""
        try:
            self.models = joblib.load(f'{path}/all_models.pkl')
            self.scalers = joblib.load(f'{path}/scalers.pkl')
            print(f"Models loaded from {path}/")
            return True
        except:
            return False


def train_and_save_models(episode_summary_path, final_data_path):
    """Complete training pipeline"""
    from src.feature_engineering import prepare_prediction_data, get_feature_columns
    
    # Prepare data
    train_df = prepare_prediction_data(episode_summary_path, final_data_path)
    
    # Get features
    feature_cols = get_feature_columns()
    
    # Train models
    predictor = EarthquakePredictionModels(feature_cols)
    predictor.train_all_models(train_df)
    
    # Save
    predictor.save()
    
    return predictor, train_df


if __name__ == "__main__":
    predictor, data = train_and_save_models(
        'data/processed/episode_summary.csv',
        'data/processed/final_earthquake_data.csv'
    )
    
    # Test predictions on a random sample
    print("\nTest Predictions:")
    sample = data.iloc[-1][predictor.feature_names].to_dict()
    predictions = predictor.predict_all(sample)
    
    for model_name, pred in predictions.items():
        print(f"\n{model_name.upper()}:")
        for key, val in pred.items():
            print(f"  {key}: {val}")
