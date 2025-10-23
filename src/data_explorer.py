"""
Data exploration module for F1 dataset.
Provides detailed analysis of the dataset structure and content.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class F1DataExplorer:
    """Explores and analyzes the F1 dataset structure and content."""
    
    def __init__(self, data: Dict[str, pd.DataFrame]):
        """Initialize with loaded data."""
        self.data = data
        
    def explore_race_schedule(self) -> None:
        """Explore race schedule to understand year structure."""
        if 'race_schedule' not in self.data:
            print("Race schedule not available")
            return
            
        df = self.data['race_schedule']
        print("Race Schedule Analysis:")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"\nFirst few rows:")
        print(df.head())
        
        # Check for year information
        year_cols = [col for col in df.columns if 'year' in col.lower() or 'season' in col.lower()]
        print(f"\nYear-related columns: {year_cols}")
        
        if year_cols:
            print(f"Year range: {df[year_cols[0]].min()} - {df[year_cols[0]].max()}")
            print(f"Unique years: {sorted(df[year_cols[0]].unique())}")
    
    def explore_race_results_structure(self) -> None:
        """Detailed exploration of race results structure."""
        if 'race_results' not in self.data:
            print("Race results not available")
            return
            
        df = self.data['race_results']
        print("\nRace Results Structure Analysis:")
        print(f"Total records: {len(df)}")
        print(f"Unique races: {df['raceId'].nunique()}")
        print(f"Unique drivers: {df['driverId'].nunique()}")
        print(f"Unique constructors: {df['constructorId'].nunique()}")
        
        # Check position distribution
        print(f"\nPosition distribution:")
        print(df['position'].value_counts().head(10))
        
        # Check grid vs position relationship
        print(f"\nGrid vs Position correlation: {df['grid'].corr(df['position']):.3f}")
        
        # Check for DNFs and status
        if 'statusId' in df.columns:
            print(f"\nStatus distribution:")
            print(df['statusId'].value_counts().head(10))
    
    def explore_qualifying_structure(self) -> None:
        """Detailed exploration of qualifying results structure."""
        if 'qualifying_results' not in self.data:
            print("Qualifying results not available")
            return
            
        df = self.data['qualifying_results']
        print("\nQualifying Results Structure Analysis:")
        print(f"Total records: {len(df)}")
        print(f"Unique races: {df['raceId'].nunique()}")
        print(f"Unique drivers: {df['driverId'].nunique()}")
        
        # Check qualifying times
        print(f"\nQualifying times analysis:")
        for col in ['q1', 'q2', 'q3']:
            if col in df.columns:
                non_null = df[col].notna().sum()
                print(f"{col}: {non_null} non-null values")
    
    def create_race_driver_mapping(self) -> pd.DataFrame:
        """Create a mapping of races to drivers and their results."""
        if 'race_results' not in self.data or 'race_schedule' not in self.data:
            print("Required data not available")
            return pd.DataFrame()
        
        race_results = self.data['race_results']
        race_schedule = self.data['race_schedule']
        
        # Merge race results with schedule if possible
        # First, let's see what we can join on
        print("Race Results columns:", list(race_results.columns))
        print("Race Schedule columns:", list(race_schedule.columns))
        
        # For now, return race results with basic info
        return race_results[['raceId', 'driverId', 'constructorId', 'grid', 'position', 'points']].copy()
    
    def analyze_missing_data(self) -> pd.DataFrame:
        """Analyze missing data across all datasets."""
        missing_data = []
        
        for name, df in self.data.items():
            missing_count = df.isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            
            for col in df.columns:
                missing_data.append({
                    'Dataset': name,
                    'Column': col,
                    'Missing_Count': missing_count[col],
                    'Missing_Percentage': missing_pct[col]
                })
        
        missing_df = pd.DataFrame(missing_data)
        missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Percentage', ascending=False)
        
        return missing_df
    
    def get_dataset_overview(self) -> None:
        """Get comprehensive overview of all datasets."""
        print("="*60)
        print("F1 DATASET OVERVIEW")
        print("="*60)
        
        for name, df in self.data.items():
            print(f"\n{name.upper()}:")
            print(f"  Shape: {df.shape}")
            print(f"  Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            print(f"  Missing values: {df.isnull().sum().sum()}")
            print(f"  Columns: {list(df.columns)}")
            
            # Show sample data
            print(f"  Sample data:")
            print(df.head(2).to_string())
            print("-" * 40)


def main():
    """Main exploration function."""
    from data_loader import F1DataLoader
    
    # Load data
    data_path = "/Users/suhasbajjuri/Desktop/F1_LinearRegression/BigF1/f1 dataset, from 1950 to 2024/formula-1-world-championship-history-1950-2024/versions/1"
    loader = F1DataLoader(data_path)
    data = loader.load_all_data()
    
    # Explore data
    explorer = F1DataExplorer(data)
    
    # Get overview
    explorer.get_dataset_overview()
    
    # Explore specific datasets
    explorer.explore_race_schedule()
    explorer.explore_race_results_structure()
    explorer.explore_qualifying_structure()
    
    # Analyze missing data
    print("\n" + "="*60)
    print("MISSING DATA ANALYSIS")
    print("="*60)
    missing_df = explorer.analyze_missing_data()
    if not missing_df.empty:
        print(missing_df)
    else:
        print("No missing data found!")


if __name__ == "__main__":
    main()
