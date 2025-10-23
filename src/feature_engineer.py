"""
Feature engineering module for F1 Race Outcome Prediction.
Implements driver/team form features, weekend context, and session signals.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class F1FeatureEngineer:
    """Feature engineering for F1 race outcome prediction."""
    
    def __init__(self, race_driver_df: pd.DataFrame):
        """Initialize with cleaned race-driver dataset."""
        self.df = race_driver_df.copy()
        self.features_df = None
        
    def create_driver_form_features(self, window_sizes: List[int] = [3, 5, 10]) -> pd.DataFrame:
        """Create driver form features using rolling windows."""
        print("Creating driver form features...")
        
        df = self.df.copy()
        df = df.sort_values(['driverId', 'year', 'round'])
        
        # Initialize feature columns
        for window in window_sizes:
            df[f'driver_avg_position_{window}'] = np.nan
            df[f'driver_points_{window}'] = np.nan
            df[f'driver_dnf_rate_{window}'] = np.nan
            df[f'driver_podium_rate_{window}'] = np.nan
            df[f'driver_top10_rate_{window}'] = np.nan
        
        # Calculate rolling features for each driver
        for driver_id in df['driverId'].unique():
            driver_data = df[df['driverId'] == driver_id].copy()
            
            for window in window_sizes:
                # Rolling average position (excluding current race)
                driver_data[f'driver_avg_position_{window}'] = (
                    driver_data['position'].shift(1).rolling(window=window, min_periods=1).mean()
                )
                
                # Rolling points
                driver_data[f'driver_points_{window}'] = (
                    driver_data['points'].shift(1).rolling(window=window, min_periods=1).sum()
                )
                
                # Rolling DNF rate
                driver_data[f'driver_dnf_rate_{window}'] = (
                    driver_data['is_dnf'].shift(1).rolling(window=window, min_periods=1).mean()
                )
                
                # Rolling podium rate (top 3)
                driver_data[f'driver_podium_rate_{window}'] = (
                    (driver_data['position'] <= 3).shift(1).rolling(window=window, min_periods=1).mean()
                )
                
                # Rolling top 10 rate
                driver_data[f'driver_top10_rate_{window}'] = (
                    (driver_data['position'] <= 10).shift(1).rolling(window=window, min_periods=1).mean()
                )
            
            # Update the main dataframe
            df.loc[df['driverId'] == driver_id, driver_data.columns] = driver_data
        
        return df
    
    def create_team_form_features(self, window_sizes: List[int] = [3, 5, 10]) -> pd.DataFrame:
        """Create team/constructor form features."""
        print("Creating team form features...")
        
        df = self.df.copy()
        df = df.sort_values(['constructorId', 'year', 'round'])
        
        # Initialize feature columns
        for window in window_sizes:
            df[f'team_avg_position_{window}'] = np.nan
            df[f'team_points_{window}'] = np.nan
            df[f'team_dnf_rate_{window}'] = np.nan
            df[f'team_podium_rate_{window}'] = np.nan
            df[f'team_reliability_{window}'] = np.nan
        
        # Calculate rolling features for each team
        for constructor_id in df['constructorId'].unique():
            team_data = df[df['constructorId'] == constructor_id].copy()
            
            for window in window_sizes:
                # Rolling average position
                team_data[f'team_avg_position_{window}'] = (
                    team_data['position'].shift(1).rolling(window=window, min_periods=1).mean()
                )
                
                # Rolling points
                team_data[f'team_points_{window}'] = (
                    team_data['points'].shift(1).rolling(window=window, min_periods=1).sum()
                )
                
                # Rolling DNF rate
                team_data[f'team_dnf_rate_{window}'] = (
                    team_data['is_dnf'].shift(1).rolling(window=window, min_periods=1).mean()
                )
                
                # Rolling podium rate
                team_data[f'team_podium_rate_{window}'] = (
                    (team_data['position'] <= 3).shift(1).rolling(window=window, min_periods=1).mean()
                )
                
                # Rolling reliability (1 - DNF rate)
                team_data[f'team_reliability_{window}'] = (
                    1 - team_data[f'team_dnf_rate_{window}']
                )
            
            # Update the main dataframe
            df.loc[df['constructorId'] == constructor_id, team_data.columns] = team_data
        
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
            
            # Qualifying performance vs teammate
            df['qualifying_vs_teammate'] = np.nan
            for race_id in df['raceId'].unique():
                race_data = df[df['raceId'] == race_id]
                for constructor_id in race_data['constructorId'].unique():
                    team_drivers = race_data[race_data['constructorId'] == constructor_id]
                    if len(team_drivers) == 2:
                        qual_positions = team_drivers['qualifying_position'].values
                        if not np.isnan(qual_positions).any():
                            diff = qual_positions[0] - qual_positions[1]
                            df.loc[(df['raceId'] == race_id) & 
                                   (df['constructorId'] == constructor_id), 
                                   'qualifying_vs_teammate'] = diff
        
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
        
        # Race number in season
        df['race_number_in_season'] = df['round']
        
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
        driver_wins = []
        for driver_id in df['driverId'].unique():
            driver_data = df[df['driverId'] == driver_id].copy()
            driver_data['driver_career_wins'] = (driver_data['position'] == 1).cumsum().shift(1).fillna(0)
            driver_wins.extend(driver_data['driver_career_wins'].tolist())
        df['driver_career_wins'] = driver_wins
        
        # Calculate career podiums
        driver_podiums = []
        for driver_id in df['driverId'].unique():
            driver_data = df[df['driverId'] == driver_id].copy()
            driver_data['driver_career_podiums'] = (driver_data['position'] <= 3).cumsum().shift(1).fillna(0)
            driver_podiums.extend(driver_data['driver_career_podiums'].tolist())
        df['driver_career_podiums'] = driver_podiums
        
        # Calculate career points
        driver_points = []
        for driver_id in df['driverId'].unique():
            driver_data = df[df['driverId'] == driver_id].copy()
            driver_data['driver_career_points'] = driver_data['points'].cumsum().shift(1).fillna(0)
            driver_points.extend(driver_data['driver_career_points'].tolist())
        df['driver_career_points'] = driver_points
        
        # Team career statistics
        df = df.sort_values(['constructorId', 'year', 'round'])
        df['team_career_races'] = df.groupby('constructorId').cumcount()
        
        # Calculate team career wins
        team_wins = []
        for constructor_id in df['constructorId'].unique():
            team_data = df[df['constructorId'] == constructor_id].copy()
            team_data['team_career_wins'] = (team_data['position'] == 1).cumsum().shift(1).fillna(0)
            team_wins.extend(team_data['team_career_wins'].tolist())
        df['team_career_wins'] = team_wins
        
        # Calculate team career podiums
        team_podiums = []
        for constructor_id in df['constructorId'].unique():
            team_data = df[df['constructorId'] == constructor_id].copy()
            team_data['team_career_podiums'] = (team_data['position'] <= 3).cumsum().shift(1).fillna(0)
            team_podiums.extend(team_data['team_career_podiums'].tolist())
        df['team_career_podiums'] = team_podiums
        
        # Circuit-specific performance
        df = df.sort_values(['driverId', 'circuitId', 'year', 'round'])
        df['driver_circuit_races'] = df.groupby(['driverId', 'circuitId']).cumcount()
        
        # Calculate circuit-specific wins
        circuit_wins = []
        for (driver_id, circuit_id), group in df.groupby(['driverId', 'circuitId']):
            group_data = group.copy()
            group_data['driver_circuit_wins'] = (group_data['position'] == 1).cumsum().shift(1).fillna(0)
            circuit_wins.extend(group_data['driver_circuit_wins'].tolist())
        df['driver_circuit_wins'] = circuit_wins
        
        # Calculate circuit-specific average position
        circuit_avg_pos = []
        for (driver_id, circuit_id), group in df.groupby(['driverId', 'circuitId']):
            group_data = group.copy()
            group_data['driver_circuit_avg_position'] = group_data['position'].expanding().mean().shift(1)
            circuit_avg_pos.extend(group_data['driver_circuit_avg_position'].tolist())
        df['driver_circuit_avg_position'] = circuit_avg_pos
        
        return df
    
    def create_target_encoding_features(self) -> pd.DataFrame:
        """Create target encoding features for categorical variables."""
        print("Creating target encoding features...")
        
        df = self.df.copy()
        df = df.sort_values(['driverId', 'year', 'round'])
        
        # Driver target encoding (rolling mean of position)
        driver_encoded = []
        for driver_id in df['driverId'].unique():
            driver_data = df[df['driverId'] == driver_id].copy()
            driver_data['driver_target_encoded'] = driver_data['position'].expanding().mean().shift(1)
            driver_encoded.extend(driver_data['driver_target_encoded'].tolist())
        df['driver_target_encoded'] = driver_encoded
        
        # Team target encoding
        df = df.sort_values(['constructorId', 'year', 'round'])
        team_encoded = []
        for constructor_id in df['constructorId'].unique():
            team_data = df[df['constructorId'] == constructor_id].copy()
            team_data['team_target_encoded'] = team_data['position'].expanding().mean().shift(1)
            team_encoded.extend(team_data['team_target_encoded'].tolist())
        df['team_target_encoded'] = team_encoded
        
        # Circuit target encoding
        df = df.sort_values(['circuitId', 'year', 'round'])
        circuit_encoded = []
        for circuit_id in df['circuitId'].unique():
            circuit_data = df[df['circuitId'] == circuit_id].copy()
            circuit_data['circuit_target_encoded'] = circuit_data['position'].expanding().mean().shift(1)
            circuit_encoded.extend(circuit_data['circuit_target_encoded'].tolist())
        df['circuit_target_encoded'] = circuit_encoded
        
        # Driver-team combination target encoding
        df = df.sort_values(['driverId', 'constructorId', 'year', 'round'])
        driver_team_encoded = []
        for (driver_id, constructor_id), group in df.groupby(['driverId', 'constructorId']):
            group_data = group.copy()
            group_data['driver_team_target_encoded'] = group_data['position'].expanding().mean().shift(1)
            driver_team_encoded.extend(group_data['driver_team_target_encoded'].tolist())
        df['driver_team_target_encoded'] = driver_team_encoded
        
        return df
    
    def create_interaction_features(self) -> pd.DataFrame:
        """Create interaction features between different variables."""
        print("Creating interaction features...")
        
        df = self.df.copy()
        
        # Grid position interactions
        if 'driver_avg_position_5' in df.columns:
            df['grid_driver_form_interaction'] = df['grid'] * df['driver_avg_position_5']
        
        if 'team_avg_position_5' in df.columns:
            df['grid_team_form_interaction'] = df['grid'] * df['team_avg_position_5']
        
        # Season phase interactions
        if 'season_phase' in df.columns:
            df['grid_season_phase_interaction'] = df['grid'] * df['season_phase'].astype('category').cat.codes
        
        # Field size interactions (if field_size exists)
        if 'field_size' in df.columns:
            df['grid_field_size_interaction'] = df['grid'] * df['field_size']
        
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
        df = self.create_interaction_features()
        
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
                           col.startswith('driver_podium_rate') or col.startswith('driver_top10_rate')],
            'Team Form': [col for col in df.columns if col.startswith('team_avg_position') or 
                         col.startswith('team_points') or col.startswith('team_dnf_rate') or
                         col.startswith('team_podium_rate') or col.startswith('team_reliability')],
            'Qualifying': [col for col in df.columns if 'grid' in col.lower() or 'qualifying' in col.lower() or
                          col.startswith('has_q') or col.startswith('reached_q')],
            'Weekend Context': [col for col in df.columns if col in ['circuit_id', 'race_round', 'race_year',
                                                                    'season_phase', 'years_since_2014',
                                                                    'race_number_in_season', 'field_size']],
            'Historical': [col for col in df.columns if 'career' in col or 'circuit' in col],
            'Target Encoding': [col for col in df.columns if 'target_encoded' in col],
            'Interactions': [col for col in df.columns if 'interaction' in col],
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
    
    def get_pre_race_features(self) -> List[str]:
        """Get list of features that are available before race start (no leakage)."""
        if self.features_df is None:
            return []
        
        # Features that are available before race start
        pre_race_features = [
            # Driver form features
            'driver_avg_position_3', 'driver_avg_position_5', 'driver_avg_position_10',
            'driver_points_3', 'driver_points_5', 'driver_points_10',
            'driver_dnf_rate_3', 'driver_dnf_rate_5', 'driver_dnf_rate_10',
            'driver_podium_rate_3', 'driver_podium_rate_5', 'driver_podium_rate_10',
            'driver_top10_rate_3', 'driver_top10_rate_5', 'driver_top10_rate_10',
            
            # Team form features
            'team_avg_position_3', 'team_avg_position_5', 'team_avg_position_10',
            'team_points_3', 'team_points_5', 'team_points_10',
            'team_dnf_rate_3', 'team_dnf_rate_5', 'team_dnf_rate_10',
            'team_podium_rate_3', 'team_podium_rate_5', 'team_podium_rate_10',
            'team_reliability_3', 'team_reliability_5', 'team_reliability_10',
            
            # Qualifying features
            'grid_position', 'grid_position_squared', 'grid_position_log',
            'qualifying_position', 'grid_qualifying_diff', 'qualifying_vs_teammate',
            'has_q1_time', 'has_q2_time', 'has_q3_time', 'reached_q3',
            
            # Weekend context
            'circuit_id', 'race_round', 'race_year', 'season_phase',
            'years_since_2014', 'race_number_in_season', 'field_size', 'driver_number',
            
            # Historical performance
            'driver_career_races', 'driver_career_wins', 'driver_career_podiums', 'driver_career_points',
            'team_career_races', 'team_career_wins', 'team_career_podiums',
            'driver_circuit_races', 'driver_circuit_wins', 'driver_circuit_avg_position',
            
            # Target encoding
            'driver_target_encoded', 'team_target_encoded', 'circuit_target_encoded', 'driver_team_target_encoded',
            
            # Interaction features
            'grid_driver_form_interaction', 'grid_team_form_interaction',
            'grid_season_phase_interaction', 'grid_field_size_interaction'
        ]
        
        # Filter to features that actually exist in the dataset
        available_features = [f for f in pre_race_features if f in self.features_df.columns]
        
        return available_features


def main():
    """Test the feature engineer."""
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
    feature_engineer = F1FeatureEngineer(race_driver_df)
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
    print("Pre-race features:", pre_race_features[:10], "..." if len(pre_race_features) > 10 else "")
    
    # Show sample of features
    print("\n" + "="*60)
    print("SAMPLE FEATURES DATA")
    print("="*60)
    sample_cols = ['raceId', 'driverRef', 'constructorRef', 'grid', 'position'] + pre_race_features[:5]
    available_cols = [col for col in sample_cols if col in features_df.columns]
    print(features_df[available_cols].head())


if __name__ == "__main__":
    main()
