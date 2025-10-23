"""
Advanced models for F1 Race Outcome Prediction.
Implements XGBoost, LightGBM, and evaluation framework.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

# Import ML libraries
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM not available")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, brier_score_loss,
    mean_squared_error, mean_absolute_error
)
from scipy.stats import spearmanr, kendalltau


class F1AdvancedModels:
    """Advanced models for F1 race outcome prediction."""
    
    def __init__(self, features_df: pd.DataFrame):
        """Initialize with features dataframe."""
        self.features_df = features_df.copy()
        self.models = {}
        self.results = {}
        
    def create_xgboost_model(self, target: str = 'target_top10'):
        """Create XGBoost model for classification."""
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost not available")
        
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1
        }
        
        return xgb.XGBClassifier(**params)
    
    def create_lightgbm_model(self, target: str = 'target_top10'):
        """Create LightGBM model for classification."""
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not available")
        
        params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }
        
        return lgb.LGBMClassifier(**params)
    
    def create_calibrated_model(self, base_model, target: str = 'target_top10') -> CalibratedClassifierCV:
        """Create calibrated version of a model."""
        return CalibratedClassifierCV(base_model, method='isotonic', cv=3)
    
    def train_model_with_validation(self, 
                                   model, 
                                   feature_cols: List[str],
                                   target_col: str,
                                   model_name: str,
                                   validation_split: float = 0.2) -> Dict[str, Any]:
        """Train a model with validation split."""
        print(f"Training {model_name} for {target_col}...")
        
        df = self.features_df.copy()
        
        # Prepare data
        X = df[feature_cols].fillna(df[feature_cols].median())
        y = df[target_col]
        
        # Remove rows with missing target
        valid_mask = ~y.isna()
        X = X[valid_mask]
        y = y[valid_mask]
        
        if len(X) == 0:
            return {'error': 'No valid data'}
        
        # Split by year for time-aware validation
        year_col = 'year' if 'year' in df.columns else 'race_year'
        years = sorted(df[year_col].unique())
        split_year = years[int(len(years) * (1 - validation_split))]
        
        train_mask = df[year_col] < split_year
        val_mask = df[year_col] >= split_year
        
        X_train = X[train_mask[valid_mask]]
        y_train = y[train_mask[valid_mask]]
        X_val = X[val_mask[valid_mask]]
        y_val = y[val_mask[valid_mask]]
        
        if len(X_train) == 0 or len(X_val) == 0:
            return {'error': 'Insufficient data for train/val split'}
        
        try:
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_val)[:, 1]
                y_pred = (y_pred_proba > 0.5).astype(int)
            else:
                y_pred = model.predict(X_val)
                y_pred_proba = None
            
            # Calculate metrics
            results = {
                'model_name': model_name,
                'target': target_col,
                'train_size': len(X_train),
                'val_size': len(X_val),
                'accuracy': accuracy_score(y_val, y_pred),
                'precision': precision_score(y_val, y_pred, zero_division=0),
                'recall': recall_score(y_val, y_pred, zero_division=0),
                'f1_score': f1_score(y_val, y_pred, zero_division=0),
            }
            
            if y_pred_proba is not None:
                try:
                    results['auc'] = roc_auc_score(y_val, y_pred_proba)
                    results['log_loss'] = log_loss(y_val, y_pred_proba)
                    results['brier_score'] = brier_score_loss(y_val, y_pred_proba)
                except:
                    results['auc'] = np.nan
                    results['log_loss'] = np.nan
                    results['brier_score'] = np.nan
            
            # Feature importance (if available)
            if hasattr(model, 'feature_importances_'):
                feature_importance = dict(zip(feature_cols, model.feature_importances_))
                results['feature_importance'] = feature_importance
            
            self.models[f"{model_name}_{target_col}"] = model
            self.results[f"{model_name}_{target_col}"] = results
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    def train_all_advanced_models(self, feature_cols: List[str]) -> Dict[str, Any]:
        """Train all advanced models."""
        print("Training all advanced models...")
        
        target_cols = ['target_top10', 'target_podium', 'target_dnf']
        all_results = {}
        
        # Define models to train
        models_to_train = [
            ('Logistic Regression', LogisticRegression(random_state=42, max_iter=1000)),
            ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42))
        ]
        
        if XGBOOST_AVAILABLE:
            models_to_train.append(('XGBoost', self.create_xgboost_model()))
        
        if LIGHTGBM_AVAILABLE:
            models_to_train.append(('LightGBM', self.create_lightgbm_model()))
        
        # Train each model for each target
        for model_name, model in models_to_train:
            for target_col in target_cols:
                result = self.train_model_with_validation(
                    model, feature_cols, target_col, model_name
                )
                
                if 'error' not in result:
                    all_results[f"{model_name}_{target_col}"] = result
                else:
                    print(f"Error with {model_name} on {target_col}: {result['error']}")
        
        return all_results
    
    def create_calibrated_models(self, feature_cols: List[str]) -> Dict[str, Any]:
        """Create calibrated versions of the best models."""
        print("Creating calibrated models...")
        
        calibrated_results = {}
        
        # Get the best performing models
        best_models = {}
        for target_col in ['target_top10', 'target_podium']:
            best_auc = 0
            best_model_name = None
            
            for result_name, result in self.results.items():
                if result['target'] == target_col and result.get('auc', 0) > best_auc:
                    best_auc = result['auc']
                    best_model_name = result_name
            
            if best_model_name:
                best_models[target_col] = best_model_name
        
        # Create calibrated versions
        for target_col, model_name in best_models.items():
            base_model = self.models[model_name]
            calibrated_model = self.create_calibrated_model(base_model, target_col)
            
            result = self.train_model_with_validation(
                calibrated_model, feature_cols, target_col, f"Calibrated_{model_name}"
            )
            
            if 'error' not in result:
                calibrated_results[f"Calibrated_{model_name}"] = result
        
        return calibrated_results
    
    def get_results_summary(self) -> pd.DataFrame:
        """Get summary of all model results."""
        if not self.results:
            return pd.DataFrame()
        
        summary_data = []
        for model_name, results in self.results.items():
            summary_data.append({
                'Model': results['model_name'],
                'Target': results['target'],
                'Train_Size': results['train_size'],
                'Val_Size': results['val_size'],
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1_Score': results['f1_score'],
                'AUC': results.get('auc', np.nan),
                'Log_Loss': results.get('log_loss', np.nan),
                'Brier_Score': results.get('brier_score', np.nan)
            })
        
        return pd.DataFrame(summary_data)
    
    def get_feature_importance_summary(self) -> pd.DataFrame:
        """Get feature importance summary across models."""
        importance_data = []
        
        for model_name, results in self.results.items():
            if 'feature_importance' in results:
                for feature, importance in results['feature_importance'].items():
                    importance_data.append({
                        'Model': results['model_name'],
                        'Target': results['target'],
                        'Feature': feature,
                        'Importance': importance
                    })
        
        if not importance_data:
            return pd.DataFrame()
        
        importance_df = pd.DataFrame(importance_data)
        
        # Calculate average importance per feature
        avg_importance = importance_df.groupby('Feature')['Importance'].agg(['mean', 'std', 'count']).reset_index()
        avg_importance = avg_importance.sort_values('mean', ascending=False)
        
        return avg_importance


def main():
    """Test the advanced models."""
    from data_loader import F1DataLoader
    from data_cleaner import F1DataCleaner
    from simple_feature_engineer import F1SimpleFeatureEngineer
    
    # Load and prepare data
    data_path = "/Users/suhasbajjuri/Desktop/F1_LinearRegression/BigF1/f1 dataset, from 1950 to 2024/formula-1-world-championship-history-1950-2024/versions/1"
    loader = F1DataLoader(data_path)
    data = loader.load_all_data()
    
    cleaner = F1DataCleaner(data)
    cleaned_data = cleaner.clean_all_data()
    race_driver_df = cleaner.create_race_driver_dataset()
    
    feature_engineer = F1SimpleFeatureEngineer(race_driver_df)
    features_df = feature_engineer.create_all_features()
    
    # Get available features
    feature_cols = [
        'grid_position', 'grid_position_squared', 'grid_position_log',
        'qualifying_position', 'grid_qualifying_diff',
        'driver_target_encoded', 'team_target_encoded', 'circuit_target_encoded',
        'driver_career_races', 'driver_career_wins', 'driver_career_podiums',
        'team_career_races', 'team_career_wins',
        'field_size', 'race_round', 'years_since_2014'
    ]
    
    # Filter to available features
    available_features = [col for col in feature_cols if col in features_df.columns]
    print(f"Using features: {available_features}")
    
    # Train advanced models
    advanced_models = F1AdvancedModels(features_df)
    results = advanced_models.train_all_advanced_models(available_features)
    
    # Get results summary
    print("\n" + "="*80)
    print("ADVANCED MODELS RESULTS SUMMARY")
    print("="*80)
    summary = advanced_models.get_results_summary()
    print(summary)
    
    # Get feature importance
    print("\n" + "="*80)
    print("FEATURE IMPORTANCE SUMMARY")
    print("="*80)
    importance_summary = advanced_models.get_feature_importance_summary()
    if not importance_summary.empty:
        print(importance_summary.head(10))
    
    # Create calibrated models
    print("\n" + "="*80)
    print("CALIBRATED MODELS")
    print("="*80)
    calibrated_results = advanced_models.create_calibrated_models(available_features)
    for model_name, result in calibrated_results.items():
        print(f"{model_name}: AUC={result.get('auc', 'N/A'):.4f}, Brier={result.get('brier_score', 'N/A'):.4f}")


if __name__ == "__main__":
    main()
