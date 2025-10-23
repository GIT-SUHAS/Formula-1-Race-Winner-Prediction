"""
Data cleaning and preprocessing module for F1 dataset.
Handles missing values, data type conversions, and hybrid era filtering.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class F1DataCleaner:
    """Cleans and preprocesses F1 dataset for the hybrid era (2014-2024)."""
    
    def __init__(self, data: Dict[str, pd.DataFrame]):
        """Initialize with loaded data."""
        self.data = data
        self.hybrid_era_start = 2014
        self.hybrid_era_end = 2024
        self.cleaned_data = {}
        
    def clean_numeric_columns(self, df: pd.DataFrame, numeric_columns: List[str]) -> pd.DataFrame:
        """Clean numeric columns by replacing '\\N' with NaN and converting to numeric."""
        df_clean = df.copy()
        
        for col in numeric_columns:
            if col in df_clean.columns:
                # Replace '\\N' with NaN
                df_clean[col] = df_clean[col].replace('\\N', np.nan)
                # Convert to numeric
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
        return df_clean
    
    def filter_hybrid_era(self, df: pd.DataFrame, year_column: str = 'year') -> pd.DataFrame:
        """Filter data to hybrid era (2014-2024)."""
        if year_column in df.columns:
            return df[(df[year_column] >= self.hybrid_era_start) & 
                     (df[year_column] <= self.hybrid_era_end)].copy()
        return df
    
    def clean_race_results(self) -> pd.DataFrame:
        """Clean race results data."""
        if 'race_results' not in self.data:
            return pd.DataFrame()
        
        df = self.data['race_results'].copy()
        
        # Define numeric columns
        numeric_cols = ['grid', 'position', 'positionOrder', 'points', 'laps', 
                       'milliseconds', 'fastestLap', 'rank', 'fastestLapSpeed', 'statusId']
        
        # Clean numeric columns
        df = self.clean_numeric_columns(df, numeric_cols)
        
        # Handle position column - convert '\\N' to NaN for DNFs
        df['position'] = df['position'].replace('\\N', np.nan)
        df['position'] = pd.to_numeric(df['position'], errors='coerce')
        
        # Create DNF flag
        df['is_dnf'] = df['position'].isna()
        
        # For DNFs, we'll use a high position number for ranking purposes
        df['position_for_ranking'] = df['position'].fillna(99)
        
        self.cleaned_data['race_results'] = df
        return df
    
    def clean_qualifying_results(self) -> pd.DataFrame:
        """Clean qualifying results data."""
        if 'qualifying_results' not in self.data:
            return pd.DataFrame()
        
        df = self.data['qualifying_results'].copy()
        
        # Clean qualifying times (q1, q2, q3)
        time_cols = ['q1', 'q2', 'q3']
        for col in time_cols:
            if col in df.columns:
                df[col] = df[col].replace('\\N', np.nan)
        
        # Clean numeric columns
        numeric_cols = ['position']
        df = self.clean_numeric_columns(df, numeric_cols)
        
        self.cleaned_data['qualifying_results'] = df
        return df
    
    def clean_race_schedule(self) -> pd.DataFrame:
        """Clean race schedule data."""
        if 'race_schedule' not in self.data:
            return pd.DataFrame()
        
        df = self.data['race_schedule'].copy()
        
        # Filter to hybrid era
        df = self.filter_hybrid_era(df, 'year')
        
        # Clean numeric columns
        numeric_cols = ['round', 'circuitId']
        df = self.clean_numeric_columns(df, numeric_cols)
        
        # Convert date columns
        date_cols = ['date', 'fp1_date', 'fp2_date', 'fp3_date', 'quali_date', 'sprint_date']
        for col in date_cols:
            if col in df.columns:
                df[col] = df[col].replace('\\N', np.nan)
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        self.cleaned_data['race_schedule'] = df
        return df
    
    def clean_driver_details(self) -> pd.DataFrame:
        """Clean driver details data."""
        if 'driver_details' not in self.data:
            return pd.DataFrame()
        
        df = self.data['driver_details'].copy()
        
        # Clean numeric columns
        numeric_cols = ['number']
        df = self.clean_numeric_columns(df, numeric_cols)
        
        # Convert date of birth
        if 'dob' in df.columns:
            df['dob'] = pd.to_datetime(df['dob'], errors='coerce')
        
        self.cleaned_data['driver_details'] = df
        return df
    
    def clean_team_details(self) -> pd.DataFrame:
        """Clean team details data."""
        if 'team_details' not in self.data:
            return pd.DataFrame()
        
        df = self.data['team_details'].copy()
        
        # Clean numeric columns
        numeric_cols = ['constructorId']
        df = self.clean_numeric_columns(df, numeric_cols)
        
        self.cleaned_data['team_details'] = df
        return df
    
    def clean_track_information(self) -> pd.DataFrame:
        """Clean track information data."""
        if 'track_information' not in self.data:
            return pd.DataFrame()
        
        df = self.data['track_information'].copy()
        
        # Clean numeric columns
        numeric_cols = ['circuitId', 'lat', 'lng', 'alt']
        df = self.clean_numeric_columns(df, numeric_cols)
        
        self.cleaned_data['track_information'] = df
        return df
    
    def clean_all_data(self) -> Dict[str, pd.DataFrame]:
        """Clean all datasets."""
        print("Cleaning F1 datasets...")
        
        # Clean each dataset
        self.clean_race_results()
        self.clean_qualifying_results()
        self.clean_race_schedule()
        self.clean_driver_details()
        self.clean_team_details()
        self.clean_track_information()
        
        print("Data cleaning completed!")
        return self.cleaned_data
    
    def get_cleaning_summary(self) -> pd.DataFrame:
        """Get summary of cleaning operations."""
        summary_data = []
        
        for name, df in self.cleaned_data.items():
            original_df = self.data.get(name, pd.DataFrame())
            
            summary_data.append({
                'Dataset': name,
                'Original_Rows': len(original_df),
                'Cleaned_Rows': len(df),
                'Original_Columns': len(original_df.columns) if not original_df.empty else 0,
                'Cleaned_Columns': len(df.columns),
                'Missing_Values': df.isnull().sum().sum(),
                'Data_Types': dict(df.dtypes.value_counts())
            })
        
        return pd.DataFrame(summary_data)
    
    def create_race_driver_dataset(self) -> pd.DataFrame:
        """Create a comprehensive race-driver dataset for modeling."""
        if not all(key in self.cleaned_data for key in ['race_results', 'race_schedule', 'driver_details', 'team_details']):
            print("Required datasets not available")
            return pd.DataFrame()
        
        race_results = self.cleaned_data['race_results']
        race_schedule = self.cleaned_data['race_schedule']
        driver_details = self.cleaned_data['driver_details']
        team_details = self.cleaned_data['team_details']
        
        # Merge race results with race schedule
        race_data = race_results.merge(
            race_schedule[['raceId', 'year', 'round', 'circuitId', 'name', 'date']], 
            on='raceId', 
            how='left'
        )
        
        # Merge with driver details
        race_data = race_data.merge(
            driver_details[['driverId', 'driverRef', 'forename', 'surname', 'nationality']], 
            on='driverId', 
            how='left'
        )
        
        # Merge with team details
        race_data = race_data.merge(
            team_details[['constructorId', 'constructorRef', 'name']], 
            on='constructorId', 
            how='left'
        )
        
        # Add qualifying data if available
        if 'qualifying_results' in self.cleaned_data:
            qualifying = self.cleaned_data['qualifying_results']
            race_data = race_data.merge(
                qualifying[['raceId', 'driverId', 'position', 'q1', 'q2', 'q3']], 
                on=['raceId', 'driverId'], 
                how='left',
                suffixes=('', '_qual')
            )
            # Rename qualifying position to avoid confusion
            race_data = race_data.rename(columns={'position_qual': 'qualifying_position'})
        
        # Filter to hybrid era
        race_data = race_data[race_data['year'].between(self.hybrid_era_start, self.hybrid_era_end)]
        
        # Sort by year, round, and position
        race_data = race_data.sort_values(['year', 'round', 'position_for_ranking'])
        
        return race_data


def main():
    """Test the data cleaner."""
    from data_loader import F1DataLoader
    
    # Load data
    data_path = "/Users/suhasbajjuri/Desktop/F1_LinearRegression/BigF1/f1 dataset, from 1950 to 2024/formula-1-world-championship-history-1950-2024/versions/1"
    loader = F1DataLoader(data_path)
    data = loader.load_all_data()
    
    # Clean data
    cleaner = F1DataCleaner(data)
    cleaned_data = cleaner.clean_all_data()
    
    # Get summary
    print("\n" + "="*60)
    print("CLEANING SUMMARY")
    print("="*60)
    summary = cleaner.get_cleaning_summary()
    print(summary)
    
    # Create race-driver dataset
    print("\n" + "="*60)
    print("RACE-DRIVER DATASET")
    print("="*60)
    race_driver_df = cleaner.create_race_driver_dataset()
    print(f"Shape: {race_driver_df.shape}")
    print(f"Columns: {list(race_driver_df.columns)}")
    print(f"Years: {sorted(race_driver_df['year'].unique())}")
    print(f"\nSample data:")
    print(race_driver_df.head())


if __name__ == "__main__":
    main()
