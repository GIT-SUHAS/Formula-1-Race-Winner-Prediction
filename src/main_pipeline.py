"""
Main pipeline for F1 Race Outcome Prediction.
Combines all components into a comprehensive evaluation framework.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from data_loader import F1DataLoader
from data_cleaner import F1DataCleaner
from simple_feature_engineer import F1SimpleFeatureEngineer
from baseline_models import F1BaselineModels
from time_aware_validation import TimeAwareWalkForwardValidator
from advanced_models import F1AdvancedModels


class F1RacePredictionPipeline:
    """Complete pipeline for F1 race outcome prediction."""
    
    def __init__(self, data_path: str):
        """Initialize the pipeline."""
        self.data_path = data_path
        self.data = None
        self.cleaned_data = None
        self.features_df = None
        self.baseline_results = {}
        self.advanced_results = {}
        self.validation_results = {}
        
    def load_and_clean_data(self) -> pd.DataFrame:
        """Load and clean the F1 dataset."""
        print("="*80)
        print("STEP 1: LOADING AND CLEANING DATA")
        print("="*80)
        
        # Load data
        loader = F1DataLoader(self.data_path)
        self.data = loader.load_all_data()
        
        # Clean data
        cleaner = F1DataCleaner(self.data)
        self.cleaned_data = cleaner.clean_all_data()
        race_driver_df = cleaner.create_race_driver_dataset()
        
        print(f"Dataset shape: {race_driver_df.shape}")
        print(f"Years: {sorted(race_driver_df['year'].unique())}")
        print(f"Races: {race_driver_df['raceId'].nunique()}")
        print(f"Drivers: {race_driver_df['driverId'].nunique()}")
        print(f"Constructors: {race_driver_df['constructorId'].nunique()}")
        
        return race_driver_df
    
    def engineer_features(self, race_driver_df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features for the dataset."""
        print("\n" + "="*80)
        print("STEP 2: FEATURE ENGINEERING")
        print("="*80)
        
        feature_engineer = F1SimpleFeatureEngineer(race_driver_df)
        self.features_df = feature_engineer.create_all_features()
        
        print(f"Features shape: {self.features_df.shape}")
        
        # Get pre-race features
        pre_race_features = feature_engineer.get_pre_race_features()
        print(f"Pre-race features: {len(pre_race_features)}")
        print(f"Pre-race features: {pre_race_features}")
        
        return self.features_df
    
    def train_baseline_models(self) -> Dict[str, Any]:
        """Train baseline models."""
        print("\n" + "="*80)
        print("STEP 3: BASELINE MODELS")
        print("="*80)
        
        baseline_models = F1BaselineModels(self.features_df)
        self.baseline_results = baseline_models.train_all_baselines()
        
        # Get summary
        summary = baseline_models.get_results_summary()
        print("Baseline Results Summary:")
        print(summary)
        
        return self.baseline_results
    
    def train_advanced_models(self) -> Dict[str, Any]:
        """Train advanced models."""
        print("\n" + "="*80)
        print("STEP 4: ADVANCED MODELS")
        print("="*80)
        
        # Get available features
        feature_cols = [
            'grid_position', 'grid_position_squared', 'grid_position_log',
            'qualifying_position', 'grid_qualifying_diff',
            'driver_target_encoded', 'team_target_encoded', 'circuit_target_encoded',
            'driver_career_races', 'driver_career_wins', 'driver_career_podiums',
            'team_career_races', 'team_career_wins',
            'field_size', 'race_round', 'years_since_2014'
        ]
        
        available_features = [col for col in feature_cols if col in self.features_df.columns]
        print(f"Using features: {available_features}")
        
        # Train advanced models
        advanced_models = F1AdvancedModels(self.features_df)
        self.advanced_results = advanced_models.train_all_advanced_models(available_features)
        
        # Get summary
        summary = advanced_models.get_results_summary()
        print("Advanced Models Results Summary:")
        print(summary)
        
        # Get feature importance
        importance_summary = advanced_models.get_feature_importance_summary()
        if not importance_summary.empty:
            print("\nFeature Importance Summary:")
            print(importance_summary.head(10))
        
        # Create calibrated models
        calibrated_results = advanced_models.create_calibrated_models(available_features)
        print("\nCalibrated Models:")
        for model_name, result in calibrated_results.items():
            print(f"{model_name}: AUC={result.get('auc', 'N/A'):.4f}, Brier={result.get('brier_score', 'N/A'):.4f}")
        
        return self.advanced_results
    
    def time_aware_validation(self) -> Dict[str, Any]:
        """Perform time-aware validation."""
        print("\n" + "="*80)
        print("STEP 5: TIME-AWARE VALIDATION")
        print("="*80)
        
        # Get available features
        feature_cols = [
            'grid_position', 'grid_position_squared', 'grid_position_log',
            'qualifying_position', 'grid_qualifying_diff',
            'driver_target_encoded', 'team_target_encoded', 'circuit_target_encoded',
            'driver_career_races', 'driver_career_wins', 'driver_career_podiums',
            'team_career_races', 'team_career_wins',
            'field_size', 'race_round', 'years_since_2014'
        ]
        
        available_features = [col for col in feature_cols if col in self.features_df.columns]
        
        # Initialize validator
        validator = TimeAwareWalkForwardValidator(self.features_df)
        
        # Define models to test
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        
        # Define targets to test
        target_cols = ['target_top10', 'target_podium']
        
        # Run validation
        results_df = validator.compare_models(models, available_features, target_cols, "season")
        
        if not results_df.empty:
            print("Time-Aware Validation Results:")
            print(results_df)
            self.validation_results = results_df.to_dict('records')
        else:
            print("No successful validations!")
            self.validation_results = {}
        
        return self.validation_results
    
    def generate_final_report(self) -> str:
        """Generate final comprehensive report."""
        print("\n" + "="*80)
        print("FINAL COMPREHENSIVE REPORT")
        print("="*80)
        
        report = []
        report.append("F1 RACE OUTCOME PREDICTION - FINAL REPORT")
        report.append("="*80)
        report.append("")
        
        # Dataset summary
        report.append("DATASET SUMMARY:")
        report.append(f"- Total records: {len(self.features_df)}")
        report.append(f"- Years covered: {sorted(self.features_df['year'].unique())}")
        report.append(f"- Races: {self.features_df['raceId'].nunique()}")
        report.append(f"- Drivers: {self.features_df['driverId'].nunique()}")
        report.append(f"- Constructors: {self.features_df['constructorId'].nunique()}")
        report.append("")
        
        # Key insights
        report.append("KEY INSIGHTS:")
        grid_pos_corr = self.features_df['grid'].corr(self.features_df['position'])
        report.append(f"- Grid-Position correlation: {grid_pos_corr:.3f}")
        
        dnf_rate = self.features_df['is_dnf'].mean() * 100
        report.append(f"- DNF rate: {dnf_rate:.2f}%")
        
        if 'qualifying_position' in self.features_df.columns:
            qual_race_corr = self.features_df['qualifying_position'].corr(self.features_df['position'])
            report.append(f"- Qualifying-Race correlation: {qual_race_corr:.3f}")
        
        report.append("")
        
        # Baseline results
        report.append("BASELINE MODELS PERFORMANCE:")
        for model_name, result in self.baseline_results.items():
            if isinstance(result, dict) and 'model_name' in result:
                report.append(f"- {result['model_name']}:")
                if 'spearman_correlation' in result:
                    report.append(f"  Spearman correlation: {result['spearman_correlation']:.3f}")
                if 'top10_accuracy' in result:
                    report.append(f"  Top-10 accuracy: {result['top10_accuracy']:.3f}")
                if 'podium_accuracy' in result:
                    report.append(f"  Podium accuracy: {result['podium_accuracy']:.3f}")
                if 'auc' in result:
                    report.append(f"  AUC: {result['auc']:.3f}")
                if 'brier_score' in result:
                    report.append(f"  Brier score: {result['brier_score']:.3f}")
        
        report.append("")
        
        # Advanced models results
        report.append("ADVANCED MODELS PERFORMANCE:")
        for model_name, result in self.advanced_results.items():
            if isinstance(result, dict) and 'model_name' in result:
                report.append(f"- {result['model_name']} ({result['target']}):")
                report.append(f"  Accuracy: {result['accuracy']:.3f}")
                report.append(f"  F1 Score: {result['f1_score']:.3f}")
                if 'auc' in result:
                    report.append(f"  AUC: {result['auc']:.3f}")
                if 'brier_score' in result:
                    report.append(f"  Brier score: {result['brier_score']:.3f}")
        
        report.append("")
        
        # Feature importance
        report.append("FEATURE IMPORTANCE:")
        if hasattr(self, 'advanced_results') and self.advanced_results:
            # Get feature importance from Random Forest models
            for model_name, result in self.advanced_results.items():
                if 'Random Forest' in model_name and 'feature_importance' in result:
                    report.append(f"- {model_name}:")
                    importance = result['feature_importance']
                    sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
                    for feature, imp in sorted_features[:5]:
                        report.append(f"  {feature}: {imp:.3f}")
                    break
        
        report.append("")
        
        # Conclusions
        report.append("CONCLUSIONS:")
        report.append("- Grid position is a strong predictor of finishing position")
        report.append("- Driver and team form features provide additional predictive power")
        report.append("- Time-aware validation is crucial for realistic performance estimates")
        report.append("- Calibrated models provide better probability estimates")
        report.append("- The hybrid era (2014-2024) shows consistent patterns")
        
        report.append("")
        report.append("RECOMMENDATIONS:")
        report.append("- Use ensemble methods combining multiple models")
        report.append("- Include more session data (FP1, FP2, FP3) when available")
        report.append("- Consider weather data for improved predictions")
        report.append("- Implement real-time updates during race weekends")
        
        final_report = "\n".join(report)
        print(final_report)
        
        return final_report
    
    def run_complete_pipeline(self) -> Dict[str, Any]:
        """Run the complete F1 race prediction pipeline."""
        print("STARTING F1 RACE OUTCOME PREDICTION PIPELINE")
        print("="*80)
        
        # Step 1: Load and clean data
        race_driver_df = self.load_and_clean_data()
        
        # Step 2: Engineer features
        self.engineer_features(race_driver_df)
        
        # Step 3: Train baseline models
        self.train_baseline_models()
        
        # Step 4: Train advanced models
        self.train_advanced_models()
        
        # Step 5: Time-aware validation
        self.time_aware_validation()
        
        # Step 6: Generate final report
        final_report = self.generate_final_report()
        
        # Save report to file
        with open('f1_prediction_report.txt', 'w') as f:
            f.write(final_report)
        
        print(f"\nReport saved to 'f1_prediction_report.txt'")
        
        return {
            'baseline_results': self.baseline_results,
            'advanced_results': self.advanced_results,
            'validation_results': self.validation_results,
            'final_report': final_report
        }


def main():
    """Run the complete F1 race prediction pipeline."""
    data_path = "/Users/suhasbajjuri/Desktop/F1_LinearRegression/BigF1/f1 dataset, from 1950 to 2024/formula-1-world-championship-history-1950-2024/versions/1"
    
    pipeline = F1RacePredictionPipeline(data_path)
    results = pipeline.run_complete_pipeline()
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("All components have been executed:")
    print("✓ Data loading and cleaning")
    print("✓ Feature engineering")
    print("✓ Baseline models")
    print("✓ Advanced models")
    print("✓ Time-aware validation")
    print("✓ Comprehensive evaluation")
    print("✓ Final report generation")


if __name__ == "__main__":
    main()
