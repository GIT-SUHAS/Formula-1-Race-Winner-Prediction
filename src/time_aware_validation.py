"""
Time-aware validation framework for F1 Race Outcome Prediction.
Implements walk-forward validation to avoid temporal leakage.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from sklearn.model_selection import BaseCrossValidator
from sklearn.base import BaseEstimator
import warnings
warnings.filterwarnings('ignore')


class TimeAwareWalkForwardValidator:
    """Time-aware walk-forward validation for F1 race prediction."""
    
    def __init__(self, features_df: pd.DataFrame):
        """Initialize with features dataframe."""
        self.features_df = features_df.copy()
        self.validation_results = {}
        
    def get_season_splits(self, min_train_seasons: int = 2) -> List[Tuple[int, int]]:
        """Get season-based train/validation splits."""
        # Use 'year' column instead of 'race_year'
        year_col = 'year' if 'year' in self.features_df.columns else 'race_year'
        years = sorted(self.features_df[year_col].unique())
        splits = []
        
        for i in range(min_train_seasons, len(years)):
            train_years = years[:i]
            val_year = years[i]
            splits.append((train_years, val_year))
        
        return splits
    
    def get_race_splits(self, min_train_races: int = 50) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Get race-based train/validation splits."""
        df = self.features_df.copy()
        # Use available year and round columns
        year_col = 'year' if 'year' in df.columns else 'race_year'
        round_col = 'round' if 'round' in df.columns else 'race_round'
        df = df.sort_values([year_col, round_col])
        
        splits = []
        race_ids = df['raceId'].unique()
        
        for i in range(min_train_races, len(race_ids)):
            train_races = race_ids[:i]
            val_race = race_ids[i]
            
            train_data = df[df['raceId'].isin(train_races)]
            val_data = df[df['raceId'] == val_race]
            
            if len(train_data) > 0 and len(val_data) > 0:
                splits.append((train_data, val_data))
        
        return splits
    
    def evaluate_model_on_split(self, 
                               train_data: pd.DataFrame, 
                               val_data: pd.DataFrame,
                               model: BaseEstimator,
                               feature_cols: List[str],
                               target_col: str,
                               model_name: str = "Model") -> Dict[str, Any]:
        """Evaluate a model on a single train/validation split."""
        
        # Prepare training data
        X_train = train_data[feature_cols].fillna(train_data[feature_cols].median())
        y_train = train_data[target_col]
        
        # Remove rows with missing target
        train_mask = ~y_train.isna()
        X_train = X_train[train_mask]
        y_train = y_train[train_mask]
        
        if len(X_train) == 0:
            return {'error': 'No valid training data'}
        
        # Prepare validation data
        X_val = val_data[feature_cols].fillna(train_data[feature_cols].median())
        y_val = val_data[target_col]
        
        # Remove rows with missing target
        val_mask = ~y_val.isna()
        X_val = X_val[val_mask]
        y_val = y_val[val_mask]
        
        if len(X_val) == 0:
            return {'error': 'No valid validation data'}
        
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
            from sklearn.metrics import (
                accuracy_score, precision_score, recall_score, f1_score,
                roc_auc_score, log_loss, brier_score_loss,
                mean_squared_error, mean_absolute_error
            )
            from scipy.stats import spearmanr, kendalltau
            
            results = {
                'model_name': model_name,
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
            
            # For regression tasks (position prediction)
            if target_col in ['target_position', 'position']:
                try:
                    spearman_corr, _ = spearmanr(y_val, y_pred)
                    kendall_corr, _ = kendalltau(y_val, y_pred)
                    results['spearman_correlation'] = spearman_corr
                    results['kendall_correlation'] = kendall_corr
                    results['mse'] = mean_squared_error(y_val, y_pred)
                    results['mae'] = mean_absolute_error(y_val, y_pred)
                except:
                    results['spearman_correlation'] = np.nan
                    results['kendall_correlation'] = np.nan
                    results['mse'] = np.nan
                    results['mae'] = np.nan
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    def cross_validate_model(self, 
                            model: BaseEstimator,
                            feature_cols: List[str],
                            target_col: str,
                            model_name: str = "Model",
                            split_type: str = "season") -> Dict[str, Any]:
        """Cross-validate a model using time-aware splits."""
        
        print(f"Cross-validating {model_name} for {target_col} using {split_type} splits...")
        
        if split_type == "season":
            splits = self.get_season_splits()
        elif split_type == "race":
            splits = self.get_race_splits()
        else:
            raise ValueError("split_type must be 'season' or 'race'")
        
        all_results = []
        
        for i, split in enumerate(splits):
            if split_type == "season":
                train_years, val_year = split
                year_col = 'year' if 'year' in self.features_df.columns else 'race_year'
                train_data = self.features_df[self.features_df[year_col].isin(train_years)]
                val_data = self.features_df[self.features_df[year_col] == val_year]
            else:
                train_data, val_data = split
            
            print(f"  Split {i+1}/{len(splits)}: Train={len(train_data)}, Val={len(val_data)}")
            
            result = self.evaluate_model_on_split(
                train_data, val_data, model, feature_cols, target_col, model_name
            )
            
            if 'error' not in result:
                all_results.append(result)
            else:
                print(f"    Error: {result['error']}")
        
        if not all_results:
            return {'error': 'No successful validations'}
        
        # Aggregate results
        aggregated_results = {}
        for key in all_results[0].keys():
            if key not in ['model_name', 'train_size', 'val_size']:
                values = [r[key] for r in all_results if not np.isnan(r[key])]
                if values:
                    aggregated_results[f'{key}_mean'] = np.mean(values)
                    aggregated_results[f'{key}_std'] = np.std(values)
                    aggregated_results[f'{key}_min'] = np.min(values)
                    aggregated_results[f'{key}_max'] = np.max(values)
                else:
                    aggregated_results[f'{key}_mean'] = np.nan
                    aggregated_results[f'{key}_std'] = np.nan
                    aggregated_results[f'{key}_min'] = np.nan
                    aggregated_results[f'{key}_max'] = np.nan
        
        aggregated_results['model_name'] = model_name
        aggregated_results['target'] = target_col
        aggregated_results['n_splits'] = len(all_results)
        aggregated_results['split_type'] = split_type
        
        return aggregated_results
    
    def compare_models(self, 
                      models: Dict[str, BaseEstimator],
                      feature_cols: List[str],
                      target_cols: List[str],
                      split_type: str = "season") -> pd.DataFrame:
        """Compare multiple models using time-aware validation."""
        
        all_results = []
        
        for model_name, model in models.items():
            for target_col in target_cols:
                result = self.cross_validate_model(
                    model, feature_cols, target_col, model_name, split_type
                )
                
                if 'error' not in result:
                    all_results.append(result)
                else:
                    print(f"Error with {model_name} on {target_col}: {result['error']}")
        
        if not all_results:
            return pd.DataFrame()
        
        # Convert to DataFrame
        results_df = pd.DataFrame(all_results)
        
        # Create summary
        summary_cols = ['model_name', 'target', 'n_splits']
        metric_cols = [col for col in results_df.columns if col.endswith('_mean')]
        summary_cols.extend(metric_cols)
        
        return results_df[summary_cols]


def main():
    """Test the time-aware validation framework."""
    from data_loader import F1DataLoader
    from data_cleaner import F1DataCleaner
    from simple_feature_engineer import F1SimpleFeatureEngineer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    
    # Load and prepare data
    data_path = "/Users/suhasbajjuri/Desktop/F1_LinearRegression/BigF1/f1 dataset, from 1950 to 2024/formula-1-world-championship-history-1950-2024/versions/1"
    loader = F1DataLoader(data_path)
    data = loader.load_all_data()
    
    cleaner = F1DataCleaner(data)
    cleaned_data = cleaner.clean_all_data()
    race_driver_df = cleaner.create_race_driver_dataset()
    
    feature_engineer = F1SimpleFeatureEngineer(race_driver_df)
    features_df = feature_engineer.create_all_features()
    
    # Initialize validator
    validator = TimeAwareWalkForwardValidator(features_df)
    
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
    
    # Define models to test
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    # Define targets to test
    target_cols = ['target_top10', 'target_podium']
    
    # Run validation
    print("\n" + "="*80)
    print("TIME-AWARE VALIDATION RESULTS")
    print("="*80)
    
    results_df = validator.compare_models(models, available_features, target_cols, "season")
    
    if not results_df.empty:
        print(results_df)
    else:
        print("No successful validations!")


if __name__ == "__main__":
    main()
