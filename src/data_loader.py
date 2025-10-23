"""
Data loading and preprocessing module for F1 Race Outcome Prediction.
Handles loading CSV files and basic data cleaning for the 2014-2024 hybrid era.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class F1DataLoader:
    """Loads and preprocesses F1 dataset for the hybrid era (2014-2024)."""
    
    def __init__(self, data_path: str):
        """
        Initialize the data loader.
        
        Args:
            data_path: Path to the dataset directory
        """
        self.data_path = Path(data_path)
        self.data = {}
        self.hybrid_era_start = 2014
        self.hybrid_era_end = 2024
        
    def load_all_data(self) -> Dict[str, pd.DataFrame]:
        """Load all CSV files from the dataset."""
        csv_files = {
            'constructor_performance': 'Constructor_Performance.csv',
            'constructor_rankings': 'Constructor_Rankings.csv',
            'driver_details': 'Driver_Details.csv',
            'driver_rankings': 'Driver_Rankings.csv',
            'lap_timings': 'Lap_Timings.csv',
            'pit_stop_records': 'Pit_Stop_Records.csv',
            'qualifying_results': 'Qualifying_Results.csv',
            'race_results': 'Race_Results.csv',
            'race_schedule': 'Race_Schedule.csv',
            'race_status': 'Race_Status.csv',
            'season_summaries': 'Season_Summaries.csv',
            'sprint_race_results': 'Sprint_Race_Results.csv',
            'team_details': 'Team_Details.csv',
            'track_information': 'Track_Information.csv'
        }
        
        for name, filename in csv_files.items():
            file_path = self.data_path / filename
            if file_path.exists():
                try:
                    df = pd.read_csv(file_path)
                    # Filter for hybrid era if year column exists
                    if 'Year' in df.columns:
                        df = df[(df['Year'] >= self.hybrid_era_start) & 
                               (df['Year'] <= self.hybrid_era_end)]
                    elif 'Season' in df.columns:
                        df = df[(df['Season'] >= self.hybrid_era_start) & 
                               (df['Season'] <= self.hybrid_era_end)]
                    
                    self.data[name] = df
                    print(f"Loaded {name}: {df.shape}")
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
            else:
                print(f"File not found: {filename}")
        
        return self.data
    
    def get_data_summary(self) -> pd.DataFrame:
        """Get summary information about loaded datasets."""
        summary_data = []
        for name, df in self.data.items():
            summary_data.append({
                'Dataset': name,
                'Rows': len(df),
                'Columns': len(df.columns),
                'Memory (MB)': df.memory_usage(deep=True).sum() / 1024**2,
                'Missing Values': df.isnull().sum().sum(),
                'Columns': list(df.columns)
            })
        return pd.DataFrame(summary_data)
    
    def examine_race_results(self) -> None:
        """Examine the race results dataset in detail."""
        if 'race_results' in self.data:
            df = self.data['race_results']
            print("Race Results Dataset Info:")
            print(f"Shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            print(f"Years: {sorted(df['Year'].unique()) if 'Year' in df.columns else 'N/A'}")
            print(f"Sample data:")
            print(df.head())
            print(f"\nMissing values per column:")
            print(df.isnull().sum())
    
    def examine_qualifying_results(self) -> None:
        """Examine the qualifying results dataset in detail."""
        if 'qualifying_results' in self.data:
            df = self.data['qualifying_results']
            print("Qualifying Results Dataset Info:")
            print(f"Shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            print(f"Years: {sorted(df['Year'].unique()) if 'Year' in df.columns else 'N/A'}")
            print(f"Sample data:")
            print(df.head())
            print(f"\nMissing values per column:")
            print(df.isnull().sum())


def main():
    """Main function to test the data loader."""
    data_path = "/Users/suhasbajjuri/Desktop/F1_LinearRegression/BigF1/f1 dataset, from 1950 to 2024/formula-1-world-championship-history-1950-2024/versions/1"
    
    loader = F1DataLoader(data_path)
    data = loader.load_all_data()
    
    print("\n" + "="*50)
    print("DATA SUMMARY")
    print("="*50)
    summary = loader.get_data_summary()
    print(summary)
    
    print("\n" + "="*50)
    print("RACE RESULTS DETAILS")
    print("="*50)
    loader.examine_race_results()
    
    print("\n" + "="*50)
    print("QUALIFYING RESULTS DETAILS")
    print("="*50)
    loader.examine_qualifying_results()


if __name__ == "__main__":
    main()
