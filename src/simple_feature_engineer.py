"""
Simplified feature engineering module for F1 Race Outcome Prediction.
Focuses on core features that work reliably.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class F1SimpleFeatureEngineer:
    """Simplified feature engineering for F1 race outcome prediction."""
    
    def __init__(self, race_driver_df: pd.DataFrame):
        """Initialize with cleaned race-driver dataset."""
        self.df = race_driver_df.copy()
        self.features_df = None
        
    def create_driver_form_features(self, window_size: int = 5) -> pd.DataFrame:
        """Create driver form features using rolling windows."""
        print("Creating driver form features...")
        
        df = self.df.copy()
        df = df.sort_values(['driverId', 'year', 'round'])
        
        # Initialize feature columns
        df[f'driver_avg_position_{window_size}'] = np.nan
        df[f'driver_points_{window_size}'] = np.nan
        df[f'driver_dnf_rate_{window_size}'] = np.nan
        df[f'driver_podium_rate_{window_size}'] = np.nan
        
        # Calculate rolling features for each driver
        for driver_id in df['driverId'].unique():
            driver_mask = df['driverId'] == driver_id
            driver_data = df[driver_mask].copy()
            
            if len(driver_data) > 1:
                # Rolling average position (excluding current race)
                df.loc[driver_mask, f'driver_avg_position_{window_size}'] = (
                    driver_data['position'].shift(1).rolling(window=window_size, min_periods=1).mean()
                )
                
                # Rolling points
                df.loc[driver_mask, f'driver_points_{window_size}'] = (
                    driver_data['points'].shift(1).rolling(window=window_size, min_periods=1).sum()
                )
                
                # Rolling DNF rate
                df.loc[driver_mask, f'driver_dnf_rate_{window_size}'] = (
                    driver_data['is_dnf'].shift(1).rolling(window=window_size, min_periods=1).mean()
                )
                
                # Rolling podium rate (top 3)
                df.loc[driver_mask, f'driver_podium_rate_{window_size}'] = (
                    (driver_data['position'] <= 3).shift(1).rolling(window=window_size, min_periods=1).mean()
                )
        
        return df
    
    def create_team_form_features(self, window_size: int = 5) -> pd.DataFrame:
        """Create team/constructor form features."""
        print("Creating team form features...")
        
        df = self.df.copy()
        df = df.sort_values(['constructorId', 'year', 'round'])
        
        # Initialize feature columns
        df[f'team_avg_position_{window_size}'] = np.nan
        df[f'team_points_{window_size}'] = np.nan
        df[f'team_dnf_rate_{window_size}'] = np.nan
        df[f'team_podium_rate_{window_size}'] = np.nan
        
        # Calculate rolling features for each team
        for constructor_id in df['constructorId'].unique():
            team_mask = df['constructorId'] == constructor_id
            team_data = df[team_mask].copy()
            
            if len(team_data) > 1:
                # Rolling average position
                df.loc[team_mask, f'team_avg_position_{window_size}'] = (
                    team_data['position'].shift(1).rolling(window=window_size, min_periods=1).mean()
                )
                
                # Rolling points
                df.loc[team_mask, f'team_points_{window_size}'] = (
                    team_data['points'].shift(1).rolling(window=window_size, min_periods=1).sum()
                )
                
                # Rolling DNF rate
                df.loc[team_mask, f'team_dnf_rate_{window_size}'] = (
                    team_data['is_dnf'].shift(1).rolling(window=window_size, min_periods=1).mean()
                )
                
                # Rolling podium rate
                df.loc[team_mask, f'team_podium_rate_{window_size}'] = (
                    (team_data['position'] <= 3).shift(1).rolling(window=window_size, min_periods=1).mean()
                )
        
        return df
    
    def create_qualifying_features(self) -> pd.DataFrame:
        """Create qualifying-related features."""
        print("Creating qualifying features...")
        
        df = self.df.copy()
        
        # Grid position features
        df['grid_position'] = df['grid']
        df['grid_position_squared'] = df['grid'] ** 2
        df['grid_position_log'] = np.log(df['grid'] + 1)
        
        # Qualifying position features (if available)
        if 'qualifying_position' in df.columns:
            df['qualifying_position'] = df['qualifying_position']
            df['grid_qualifying_diff'] = df['grid'] - df['qualifying_position']
        
        # Qualifying time features (if available)
        if 'q1' in df.columns:
            df['has_q1_time'] = df['q1'].notna().astype(int)
            df['has_q2_time'] = df['q2'].notna().astype(int)
            df['has_q3_time'] = df['q3'].notna().astype(int)
            df['reached_q3'] = df['has_q3_time']
        
        return df
    
    def create_weekend_context_features(self) -> pd.DataFrame:
        """Create weekend context features."""
        print("Creating weekend context features...")
        
        df = self.df.copy()
        
        # Circuit features
        df['circuit_id'] = df['circuitId']
        
        # Race weekend features
        df['race_round'] = df['round']
        df['race_year'] = df['year']
        
        # Season phase (early/mid/late)
        df['season_phase'] = pd.cut(df['round'], bins=3, labels=['early', 'mid', 'late'])
        
        # Year features
        df['years_since_2014'] = df['year'] - 2014
        
        # Field size (number of drivers in race)
        field_size = df.groupby('raceId').size()
        df['field_size'] = df['raceId'].map(field_size)
        
        # Driver number in race
        df['driver_number'] = df['number']
        
        return df
    
    def create_historical_performance_features(self) -> pd.DataFrame:
        """Create historical performance features."""
        print("Creating historical performance features...")
        
        df = self.df.copy()
        df = df.sort_values(['driverId', 'year', 'round'])
        
        # Driver career statistics
        df['driver_career_races'] = df.groupby('driverId').cumcount()
        
        # Calculate career wins
        df['driver_career_wins'] = 0
        for driver_id in df['driverId'].unique():
            driver_mask = df['driverId'] == driver_id
            driver_data = df[driver_mask].copy()
            if len(driver_data) > 1:
                df.loc[driver_mask, 'driver_career_wins'] = (
                    (driver_data['position'] == 1).cumsum().shift(1).fillna(0)
                )
        
        # Calculate career podiums
        df['driver_career_podiums'] = 0
        for driver_id in df['driverId'].unique():
            driver_mask = df['driverId'] == driver_id
            driver_data = df[driver_mask].copy()
            if len(driver_data) > 1:
                df.loc[driver_mask, 'driver_career_podiums'] = (
                    (driver_data['position'] <= 3).cumsum().shift(1).fillna(0)
                )
        
        # Calculate career points
        df['driver_career_points'] = 0
        for driver_id in df['driverId'].unique():
            driver_mask = df['driverId'] == driver_id
            driver_data = df[driver_mask].copy()
            if len(driver_data) > 1:
                df.loc[driver_mask, 'driver_career_points'] = (
                    driver_data['points'].cumsum().shift(1).fillna(0)
                )
        
        # Team career statistics
        df = df.sort_values(['constructorId', 'year', 'round'])
        df['team_career_races'] = df.groupby('constructorId').cumcount()
        
        # Calculate team career wins
        df['team_career_wins'] = 0
        for constructor_id in df['constructorId'].unique():
            team_mask = df['constructorId'] == constructor_id
            team_data = df[team_mask].copy()
            if len(team_data) > 1:
                df.loc[team_mask, 'team_career_wins'] = (
                    (team_data['position'] == 1).cumsum().shift(1).fillna(0)
                )
        
        return df
    
    def create_target_encoding_features(self) -> pd.DataFrame:
        """Create target encoding features for categorical variables."""
        print("Creating target encoding features...")
        
        df = self.df.copy()
        df = df.sort_values(['driverId', 'year', 'round'])
        
        # Driver target encoding (rolling mean of position)
        df['driver_target_encoded'] = np.nan
        for driver_id in df['driverId'].unique():
            driver_mask = df['driverId'] == driver_id
            driver_data = df[driver_mask].copy()
            if len(driver_data) > 1:
                df.loc[driver_mask, 'driver_target_encoded'] = (
                    driver_data['position'].expanding().mean().shift(1)
                )
        
        # Team target encoding
        df = df.sort_values(['constructorId', 'year', 'round'])
        df['team_target_encoded'] = np.nan
        for constructor_id in df['constructorId'].unique():
            team_mask = df['constructorId'] == constructor_id
            team_data = df[team_mask].copy()
            if len(team_data) > 1:
                df.loc[team_mask, 'team_target_encoded'] = (
                    team_data['position'].expanding().mean().shift(1)
                )
        
        # Circuit target encoding
        df = df.sort_values(['circuitId', 'year', 'round'])
        df['circuit_target_encoded'] = np.nan
        for circuit_id in df['circuitId'].unique():
            circuit_mask = df['circuitId'] == circuit_id
            circuit_data = df[circuit_mask].copy()
            if len(circuit_data) > 1:
                df.loc[circuit_mask, 'circuit_target_encoded'] = (
                    circuit_data['position'].expanding().mean().shift(1)
                )
        
        return df
    
    def create_all_features(self) -> pd.DataFrame:
        """Create all features for the dataset."""
        print("Creating all features for F1 race outcome prediction...")
        
        # Start with base features
        df = self.df.copy()
        
        # Create different feature groups
        df = self.create_driver_form_features()
        df = self.create_team_form_features()
        df = self.create_qualifying_features()
        df = self.create_weekend_context_features()
        df = self.create_historical_performance_features()
        df = self.create_target_encoding_features()
        
        # Create target variables
        df['target_position'] = df['position']
        df['target_podium'] = (df['position'] <= 3).astype(int)
        df['target_top10'] = (df['position'] <= 10).astype(int)
        df['target_dnf'] = df['is_dnf'].astype(int)
        
        # Create ranking target (for learning-to-rank)
        df['target_ranking'] = df['position_for_ranking']
        
        self.features_df = df
        print(f"Feature engineering completed! Shape: {df.shape}")
        
        return df
    
    def get_pre_race_features(self) -> List[str]:
        """Get list of features that are available before race start (no leakage)."""
        if self.features_df is None:
            return []
        
        # Features that are available before race start
        pre_race_features = [
            # Driver form features
            'driver_avg_position_5', 'driver_points_5', 'driver_dnf_rate_5', 'driver_podium_rate_5',
            
            # Team form features
            'team_avg_position_5', 'team_points_5', 'team_dnf_rate_5', 'team_podium_rate_5',
            
            # Qualifying features
            'grid_position', 'grid_position_squared', 'grid_position_log',
            'qualifying_position', 'grid_qualifying_diff',
            'has_q1_time', 'has_q2_time', 'has_q3_time', 'reached_q3',
            
            # Weekend context
            'circuit_id', 'race_round', 'race_year', 'season_phase',
            'years_since_2014', 'field_size', 'driver_number',
            
            # Historical performance
            'driver_career_races', 'driver_career_wins', 'driver_career_podiums', 'driver_career_points',
            'team_career_races', 'team_career_wins',
            
            # Target encoding
            'driver_target_encoded', 'team_target_encoded', 'circuit_target_encoded'
        ]
        
        # Filter to features that actually exist in the dataset
        available_features = [f for f in pre_race_features if f in self.features_df.columns]
        
        return available_features
    
    def get_feature_summary(self) -> pd.DataFrame:
        """Get summary of created features."""
        if self.features_df is None:
            print("Features not created yet!")
            return pd.DataFrame()
        
        df = self.features_df
        
        # Categorize features
        feature_categories = {
            'Driver Form': [col for col in df.columns if col.startswith('driver_avg_position') or 
                           col.startswith('driver_points') or col.startswith('driver_dnf_rate') or
                           col.startswith('driver_podium_rate')],
            'Team Form': [col for col in df.columns if col.startswith('team_avg_position') or 
                         col.startswith('team_points') or col.startswith('team_dnf_rate') or
                         col.startswith('team_podium_rate')],
            'Qualifying': [col for col in df.columns if 'grid' in col.lower() or 'qualifying' in col.lower() or
                          col.startswith('has_q') or col.startswith('reached_q')],
            'Weekend Context': [col for col in df.columns if col in ['circuit_id', 'race_round', 'race_year',
                                                                    'season_phase', 'years_since_2014',
                                                                    'field_size', 'driver_number']],
            'Historical': [col for col in df.columns if 'career' in col],
            'Target Encoding': [col for col in df.columns if 'target_encoded' in col],
            'Targets': [col for col in df.columns if col.startswith('target_')]
        }
        
        summary_data = []
        for category, features in feature_categories.items():
            if features:
                summary_data.append({
                    'Category': category,
                    'Feature_Count': len(features),
                    'Features': features[:5] if len(features) > 5 else features  # Show first 5
                })
        
        return pd.DataFrame(summary_data)


def main():
    """Test the simplified feature engineer."""
    from data_loader import F1DataLoader
    from data_cleaner import F1DataCleaner
    
    # Load and clean data
    data_path = "/Users/suhasbajjuri/Desktop/F1_LinearRegression/BigF1/f1 dataset, from 1950 to 2024/formula-1-world-championship-history-1950-2024/versions/1"
    loader = F1DataLoader(data_path)
    data = loader.load_all_data()
    
    cleaner = F1DataCleaner(data)
    cleaned_data = cleaner.clean_all_data()
    race_driver_df = cleaner.create_race_driver_dataset()
    
    # Create features
    feature_engineer = F1SimpleFeatureEngineer(race_driver_df)
    features_df = feature_engineer.create_all_features()
    
    # Get feature summary
    print("\n" + "="*60)
    print("FEATURE SUMMARY")
    print("="*60)
    summary = feature_engineer.get_feature_summary()
    print(summary)
    
    # Get pre-race features
    print("\n" + "="*60)
    print("PRE-RACE FEATURES")
    print("="*60)
    pre_race_features = feature_engineer.get_pre_race_features()
    print(f"Number of pre-race features: {len(pre_race_features)}")
    print("Pre-race features:", pre_race_features)
    
    # Show sample of features
    print("\n" + "="*60)
    print("SAMPLE FEATURES DATA")
    print("="*60)
    sample_cols = ['raceId', 'driverRef', 'constructorRef', 'grid', 'position'] + pre_race_features[:5]
    available_cols = [col for col in sample_cols if col in features_df.columns]
    print(features_df[available_cols].head())
    
    # Show missing values
    print("\n" + "="*60)
    print("MISSING VALUES IN FEATURES")
    print("="*60)
    missing_data = features_df[pre_race_features].isnull().sum()
    missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
    if not missing_data.empty:
        print(missing_data)
    else:
        print("No missing values in pre-race features!")


if __name__ == "__main__":
    main()
