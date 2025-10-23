"""
Baseline models and evaluation framework for F1 Race Outcome Prediction.
Implements Grid Baseline, Persistence Baseline, and Simple Classifier.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, brier_score_loss,
    mean_squared_error, mean_absolute_error
)
from scipy.stats import spearmanr, kendalltau
import warnings
warnings.filterwarnings('ignore')


class F1BaselineModels:
    """Baseline models for F1 race outcome prediction."""
    
    def __init__(self, features_df: pd.DataFrame):
        """Initialize with features dataframe."""
        self.features_df = features_df.copy()
        self.results = {}
        
    def grid_baseline(self) -> Dict[str, Any]:
        """Naive Grid Baseline: Predict finish order = starting grid."""
        print("Training Grid Baseline...")
        
        df = self.features_df.copy()
        
        # For each race, predict position = grid position
        predictions = []
        actual_positions = []
        
        for race_id in df['raceId'].unique():
            race_data = df[df['raceId'] == race_id].copy()
            
            # Sort by grid position to get predicted ranking
            race_data = race_data.sort_values('grid')
            race_data['predicted_position'] = range(1, len(race_data) + 1)
            
            predictions.extend(race_data['predicted_position'].tolist())
            actual_positions.extend(race_data['position'].tolist())
        
        # Calculate metrics
        predictions = np.array(predictions)
        actual_positions = np.array(actual_positions)
        
        # Remove NaN values
        valid_mask = ~(np.isnan(predictions) | np.isnan(actual_positions))
        predictions = predictions[valid_mask]
        actual_positions = actual_positions[valid_mask]
        
        # Ranking metrics
        spearman_corr, _ = spearmanr(predictions, actual_positions)
        kendall_corr, _ = kendalltau(predictions, actual_positions)
        
        # Position accuracy
        mse = mean_squared_error(actual_positions, predictions)
        mae = mean_absolute_error(actual_positions, predictions)
        
        # Classification metrics for top-10
        top10_predictions = (predictions <= 10).astype(int)
        top10_actual = (actual_positions <= 10).astype(int)
        
        top10_accuracy = accuracy_score(top10_actual, top10_predictions)
        top10_precision = precision_score(top10_actual, top10_predictions, zero_division=0)
        top10_recall = recall_score(top10_actual, top10_predictions, zero_division=0)
        top10_f1 = f1_score(top10_actual, top10_predictions, zero_division=0)
        
        # Classification metrics for podium
        podium_predictions = (predictions <= 3).astype(int)
        podium_actual = (actual_positions <= 3).astype(int)
        
        podium_accuracy = accuracy_score(podium_actual, podium_predictions)
        podium_precision = precision_score(podium_actual, podium_predictions, zero_division=0)
        podium_recall = recall_score(podium_actual, podium_predictions, zero_division=0)
        podium_f1 = f1_score(podium_actual, podium_predictions, zero_division=0)
        
        results = {
            'model_name': 'Grid Baseline',
            'spearman_correlation': spearman_corr,
            'kendall_correlation': kendall_corr,
            'mse': mse,
            'mae': mae,
            'top10_accuracy': top10_accuracy,
            'top10_precision': top10_precision,
            'top10_recall': top10_recall,
            'top10_f1': top10_f1,
            'podium_accuracy': podium_accuracy,
            'podium_precision': podium_precision,
            'podium_recall': podium_recall,
            'podium_f1': podium_f1
        }
        
        self.results['grid_baseline'] = results
        return results
    
    def persistence_baseline(self) -> Dict[str, Any]:
        """Persistence Baseline: Rank by recent form."""
        print("Training Persistence Baseline...")
        
        df = self.features_df.copy()
        
        # Use driver's recent average position as prediction
        predictions = []
        actual_positions = []
        
        for race_id in df['raceId'].unique():
            race_data = df[df['raceId'] == race_id].copy()
            
            # Use driver's recent form (last 5 races average position)
            if 'driver_avg_position_5' in race_data.columns:
                race_data['predicted_position'] = race_data['driver_avg_position_5']
            else:
                # Fallback to grid position if no form data
                race_data['predicted_position'] = race_data['grid']
            
            # Sort by predicted position to get ranking
            race_data = race_data.sort_values('predicted_position')
            race_data['predicted_ranking'] = range(1, len(race_data) + 1)
            
            predictions.extend(race_data['predicted_ranking'].tolist())
            actual_positions.extend(race_data['position'].tolist())
        
        # Calculate metrics (same as grid baseline)
        predictions = np.array(predictions)
        actual_positions = np.array(actual_positions)
        
        # Remove NaN values
        valid_mask = ~(np.isnan(predictions) | np.isnan(actual_positions))
        predictions = predictions[valid_mask]
        actual_positions = actual_positions[valid_mask]
        
        # Ranking metrics
        spearman_corr, _ = spearmanr(predictions, actual_positions)
        kendall_corr, _ = kendalltau(predictions, actual_positions)
        
        # Position accuracy
        mse = mean_squared_error(actual_positions, predictions)
        mae = mean_absolute_error(actual_positions, predictions)
        
        # Classification metrics for top-10
        top10_predictions = (predictions <= 10).astype(int)
        top10_actual = (actual_positions <= 10).astype(int)
        
        top10_accuracy = accuracy_score(top10_actual, top10_predictions)
        top10_precision = precision_score(top10_actual, top10_predictions, zero_division=0)
        top10_recall = recall_score(top10_actual, top10_predictions, zero_division=0)
        top10_f1 = f1_score(top10_actual, top10_predictions, zero_division=0)
        
        # Classification metrics for podium
        podium_predictions = (predictions <= 3).astype(int)
        podium_actual = (actual_positions <= 3).astype(int)
        
        podium_accuracy = accuracy_score(podium_actual, podium_predictions)
        podium_precision = precision_score(podium_actual, podium_predictions, zero_division=0)
        podium_recall = recall_score(podium_actual, podium_predictions, zero_division=0)
        podium_f1 = f1_score(podium_actual, podium_predictions, zero_division=0)
        
        results = {
            'model_name': 'Persistence Baseline',
            'spearman_correlation': spearman_corr,
            'kendall_correlation': kendall_corr,
            'mse': mse,
            'mae': mae,
            'top10_accuracy': top10_accuracy,
            'top10_precision': top10_precision,
            'top10_recall': top10_recall,
            'top10_f1': top10_f1,
            'podium_accuracy': podium_accuracy,
            'podium_precision': podium_precision,
            'podium_recall': podium_recall,
            'podium_f1': podium_f1
        }
        
        self.results['persistence_baseline'] = results
        return results
    
    def simple_classifier(self, target: str = 'target_top10') -> Dict[str, Any]:
        """Simple Logistic Regression classifier."""
        print(f"Training Simple Classifier for {target}...")
        
        df = self.features_df.copy()
        
        # Get pre-race features
        feature_cols = [
            'grid_position', 'grid_position_squared', 'grid_position_log',
            'qualifying_position', 'grid_qualifying_diff',
            'driver_target_encoded', 'team_target_encoded', 'circuit_target_encoded',
            'driver_career_races', 'driver_career_wins', 'driver_career_podiums',
            'team_career_races', 'team_career_wins',
            'field_size', 'race_round', 'years_since_2014'
        ]
        
        # Filter to available features
        available_features = [col for col in feature_cols if col in df.columns]
        
        # Prepare data
        X = df[available_features].fillna(df[available_features].median())
        y = df[target]
        
        # Remove rows with missing target
        valid_mask = ~y.isna()
        X = X[valid_mask]
        y = y[valid_mask]
        
        if len(X) == 0:
            print(f"No valid data for {target}")
            return {}
        
        # Train model
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X, y)
        
        # Predictions
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, zero_division=0)
        recall = recall_score(y, y_pred, zero_division=0)
        f1 = f1_score(y, y_pred, zero_division=0)
        
        try:
            auc = roc_auc_score(y, y_pred_proba)
        except:
            auc = 0.0
        
        try:
            logloss = log_loss(y, y_pred_proba)
        except:
            logloss = float('inf')
        
        try:
            brier = brier_score_loss(y, y_pred_proba)
        except:
            brier = float('inf')
        
        results = {
            'model_name': f'Simple Classifier ({target})',
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'log_loss': logloss,
            'brier_score': brier,
            'features_used': available_features
        }
        
        self.results[f'simple_classifier_{target}'] = results
        return results
    
    def train_all_baselines(self) -> Dict[str, Any]:
        """Train all baseline models."""
        print("Training all baseline models...")
        
        # Grid baseline
        self.grid_baseline()
        
        # Persistence baseline
        self.persistence_baseline()
        
        # Simple classifiers for different targets
        self.simple_classifier('target_top10')
        self.simple_classifier('target_podium')
        self.simple_classifier('target_dnf')
        
        return self.results
    
    def get_results_summary(self) -> pd.DataFrame:
        """Get summary of all baseline results."""
        if not self.results:
            return pd.DataFrame()
        
        summary_data = []
        for model_name, results in self.results.items():
            summary_data.append({
                'Model': results['model_name'],
                'Spearman_Correlation': results.get('spearman_correlation', np.nan),
                'Kendall_Correlation': results.get('kendall_correlation', np.nan),
                'MSE': results.get('mse', np.nan),
                'MAE': results.get('mae', np.nan),
                'Top10_Accuracy': results.get('top10_accuracy', np.nan),
                'Top10_F1': results.get('top10_f1', np.nan),
                'Podium_Accuracy': results.get('podium_accuracy', np.nan),
                'Podium_F1': results.get('podium_f1', np.nan),
                'AUC': results.get('auc', np.nan),
                'Log_Loss': results.get('log_loss', np.nan),
                'Brier_Score': results.get('brier_score', np.nan)
            })
        
        return pd.DataFrame(summary_data)


def main():
    """Test the baseline models."""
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
    
    # Train baseline models
    baseline_models = F1BaselineModels(features_df)
    results = baseline_models.train_all_baselines()
    
    # Get results summary
    print("\n" + "="*80)
    print("BASELINE MODELS RESULTS SUMMARY")
    print("="*80)
    summary = baseline_models.get_results_summary()
    print(summary)
    
    # Show individual results
    print("\n" + "="*80)
    print("DETAILED RESULTS")
    print("="*80)
    for model_name, result in results.items():
        print(f"\n{result['model_name']}:")
        for metric, value in result.items():
            if metric != 'model_name' and metric != 'features_used':
                print(f"  {metric}: {value:.4f}")


if __name__ == "__main__":
    main()
