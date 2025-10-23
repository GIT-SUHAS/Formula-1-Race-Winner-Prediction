"""
Exploratory Data Analysis module for F1 dataset.
Provides comprehensive analysis and visualizations of the cleaned dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class F1EDA:
    """Comprehensive EDA for F1 dataset."""
    
    def __init__(self, race_driver_df: pd.DataFrame):
        """Initialize with cleaned race-driver dataset."""
        self.df = race_driver_df.copy()
        self.hybrid_era_start = 2014
        self.hybrid_era_end = 2024
        
    def basic_dataset_info(self) -> None:
        """Print basic information about the dataset."""
        print("="*60)
        print("F1 DATASET BASIC INFORMATION")
        print("="*60)
        print(f"Dataset shape: {self.df.shape}")
        print(f"Years covered: {sorted(self.df['year'].unique())}")
        print(f"Number of races: {self.df['raceId'].nunique()}")
        print(f"Number of drivers: {self.df['driverId'].nunique()}")
        print(f"Number of constructors: {self.df['constructorId'].nunique()}")
        print(f"Number of circuits: {self.df['circuitId'].nunique()}")
        
        print(f"\nMissing values per column:")
        missing_data = self.df.isnull().sum()
        missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
        if not missing_data.empty:
            print(missing_data)
        else:
            print("No missing values!")
    
    def analyze_position_distribution(self) -> None:
        """Analyze finishing position distribution."""
        print("\n" + "="*60)
        print("POSITION DISTRIBUTION ANALYSIS")
        print("="*60)
        
        # Overall position distribution
        position_counts = self.df['position'].value_counts().sort_index()
        print("Position distribution:")
        print(position_counts.head(20))
        
        # DNF analysis
        dnf_rate = self.df['is_dnf'].mean() * 100
        print(f"\nDNF rate: {dnf_rate:.2f}%")
        
        # Position by year
        yearly_positions = self.df.groupby('year')['position'].agg(['mean', 'std', 'count'])
        print(f"\nAverage finishing position by year:")
        print(yearly_positions)
    
    def analyze_grid_vs_position(self) -> None:
        """Analyze relationship between starting grid and finishing position."""
        print("\n" + "="*60)
        print("GRID vs POSITION ANALYSIS")
        print("="*60)
        
        # Correlation
        correlation = self.df['grid'].corr(self.df['position'])
        print(f"Grid-Position correlation: {correlation:.3f}")
        
        # Positions gained/lost
        self.df['positions_gained'] = self.df['grid'] - self.df['position']
        avg_positions_gained = self.df['positions_gained'].mean()
        print(f"Average positions gained: {avg_positions_gained:.2f}")
        
        # Grid vs position by position
        grid_pos_stats = self.df.groupby('position')['grid'].agg(['mean', 'std', 'count'])
        print(f"\nAverage starting grid by finishing position:")
        print(grid_pos_stats.head(10))
    
    def analyze_team_performance(self) -> None:
        """Analyze team/constructor performance."""
        print("\n" + "="*60)
        print("TEAM PERFORMANCE ANALYSIS")
        print("="*60)
        
        # Team performance by year
        team_performance = self.df.groupby(['year', 'constructorRef'])['position'].agg(['mean', 'count']).reset_index()
        team_performance = team_performance[team_performance['count'] >= 10]  # Teams with at least 10 races
        
        print("Top teams by average position (2014-2024):")
        top_teams = team_performance.groupby('constructorRef')['mean'].mean().sort_values().head(10)
        print(top_teams)
        
        # Team consistency (standard deviation of positions)
        team_consistency = self.df.groupby('constructorRef')['position'].agg(['mean', 'std']).reset_index()
        team_consistency = team_consistency[team_consistency['std'].notna()]
        team_consistency = team_consistency.sort_values('std')
        
        print(f"\nMost consistent teams (lowest position std dev):")
        print(team_consistency.head(10))
    
    def analyze_driver_performance(self) -> None:
        """Analyze driver performance."""
        print("\n" + "="*60)
        print("DRIVER PERFORMANCE ANALYSIS")
        print("="*60)
        
        # Driver performance by year
        driver_performance = self.df.groupby(['year', 'driverRef'])['position'].agg(['mean', 'count']).reset_index()
        driver_performance = driver_performance[driver_performance['count'] >= 10]  # Drivers with at least 10 races
        
        print("Top drivers by average position (2014-2024):")
        top_drivers = driver_performance.groupby('driverRef')['mean'].mean().sort_values().head(15)
        print(top_drivers)
        
        # Driver consistency
        driver_consistency = self.df.groupby('driverRef')['position'].agg(['mean', 'std', 'count']).reset_index()
        driver_consistency = driver_consistency[driver_consistency['count'] >= 20]  # Drivers with at least 20 races
        driver_consistency = driver_consistency.sort_values('std')
        
        print(f"\nMost consistent drivers (lowest position std dev):")
        print(driver_consistency.head(10))
    
    def analyze_qualifying_performance(self) -> None:
        """Analyze qualifying performance."""
        print("\n" + "="*60)
        print("QUALIFYING PERFORMANCE ANALYSIS")
        print("="*60)
        
        if 'qualifying_position' in self.df.columns:
            # Qualifying vs race position correlation
            qual_race_corr = self.df['qualifying_position'].corr(self.df['position'])
            print(f"Qualifying-Race position correlation: {qual_race_corr:.3f}")
            
            # Average qualifying position by team
            team_qual = self.df.groupby('constructorRef')['qualifying_position'].agg(['mean', 'std']).reset_index()
            team_qual = team_qual[team_qual['mean'].notna()]
            team_qual = team_qual.sort_values('mean')
            
            print(f"\nBest qualifying teams (average qualifying position):")
            print(team_qual.head(10))
        else:
            print("Qualifying data not available")
    
    def analyze_seasonal_trends(self) -> None:
        """Analyze trends across seasons."""
        print("\n" + "="*60)
        print("SEASONAL TRENDS ANALYSIS")
        print("="*60)
        
        # Races per year
        races_per_year = self.df.groupby('year')['raceId'].nunique()
        print("Races per year:")
        print(races_per_year)
        
        # Average field size
        field_size = self.df.groupby(['year', 'raceId']).size().groupby('year').mean()
        print(f"\nAverage field size per year:")
        print(field_size)
        
        # DNF rate by year
        dnf_by_year = self.df.groupby('year')['is_dnf'].mean() * 100
        print(f"\nDNF rate by year:")
        print(dnf_by_year)
    
    def create_visualizations(self, save_plots: bool = False) -> None:
        """Create key visualizations."""
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)
        
        # Set up the plotting area
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('F1 Dataset Analysis - Hybrid Era (2014-2024)', fontsize=16)
        
        # 1. Position distribution
        axes[0, 0].hist(self.df['position'].dropna(), bins=20, alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Finishing Position Distribution')
        axes[0, 0].set_xlabel('Position')
        axes[0, 0].set_ylabel('Frequency')
        
        # 2. Grid vs Position scatter
        sample_data = self.df.sample(min(1000, len(self.df)))  # Sample for performance
        axes[0, 1].scatter(sample_data['grid'], sample_data['position'], alpha=0.5)
        axes[0, 1].set_title('Starting Grid vs Finishing Position')
        axes[0, 1].set_xlabel('Starting Grid')
        axes[0, 1].set_ylabel('Finishing Position')
        
        # 3. DNF rate by year
        dnf_by_year = self.df.groupby('year')['is_dnf'].mean() * 100
        axes[0, 2].plot(dnf_by_year.index, dnf_by_year.values, marker='o')
        axes[0, 2].set_title('DNF Rate by Year')
        axes[0, 2].set_xlabel('Year')
        axes[0, 2].set_ylabel('DNF Rate (%)')
        
        # 4. Top teams average position
        team_performance = self.df.groupby('constructorRef')['position'].mean().sort_values().head(10)
        axes[1, 0].barh(range(len(team_performance)), team_performance.values)
        axes[1, 0].set_yticks(range(len(team_performance)))
        axes[1, 0].set_yticklabels(team_performance.index)
        axes[1, 0].set_title('Top 10 Teams by Average Position')
        axes[1, 0].set_xlabel('Average Position')
        
        # 5. Positions gained distribution
        positions_gained = self.df['positions_gained'].dropna()
        axes[1, 1].hist(positions_gained, bins=30, alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('Positions Gained Distribution')
        axes[1, 1].set_xlabel('Positions Gained')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].axvline(0, color='red', linestyle='--', alpha=0.7)
        
        # 6. Races per year
        races_per_year = self.df.groupby('year')['raceId'].nunique()
        axes[1, 2].bar(races_per_year.index, races_per_year.values)
        axes[1, 2].set_title('Number of Races per Year')
        axes[1, 2].set_xlabel('Year')
        axes[1, 2].set_ylabel('Number of Races')
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('f1_eda_plots.png', dpi=300, bbox_inches='tight')
            print("Plots saved as 'f1_eda_plots.png'")
        
        plt.show()
    
    def generate_summary_report(self) -> str:
        """Generate a comprehensive summary report."""
        report = []
        report.append("F1 RACE OUTCOME PREDICTION - EDA SUMMARY REPORT")
        report.append("="*60)
        report.append(f"Dataset: {self.df.shape[0]} records, {self.df.shape[1]} columns")
        report.append(f"Period: {self.hybrid_era_start}-{self.hybrid_era_end} (Hybrid Era)")
        report.append(f"Races: {self.df['raceId'].nunique()}")
        report.append(f"Drivers: {self.df['driverId'].nunique()}")
        report.append(f"Constructors: {self.df['constructorId'].nunique()}")
        report.append("")
        
        # Key insights
        report.append("KEY INSIGHTS:")
        report.append(f"- Grid-Position correlation: {self.df['grid'].corr(self.df['position']):.3f}")
        report.append(f"- DNF rate: {self.df['is_dnf'].mean()*100:.2f}%")
        report.append(f"- Average positions gained: {self.df['positions_gained'].mean():.2f}")
        
        if 'qualifying_position' in self.df.columns:
            report.append(f"- Qualifying-Race correlation: {self.df['qualifying_position'].corr(self.df['position']):.3f}")
        
        return "\n".join(report)


def main():
    """Run comprehensive EDA."""
    from data_loader import F1DataLoader
    from data_cleaner import F1DataCleaner
    
    # Load and clean data
    data_path = "/Users/suhasbajjuri/Desktop/F1_LinearRegression/BigF1/f1 dataset, from 1950 to 2024/formula-1-world-championship-history-1950-2024/versions/1"
    loader = F1DataLoader(data_path)
    data = loader.load_all_data()
    
    cleaner = F1DataCleaner(data)
    cleaned_data = cleaner.clean_all_data()
    race_driver_df = cleaner.create_race_driver_dataset()
    
    # Run EDA
    eda = F1EDA(race_driver_df)
    
    # Generate all analyses
    eda.basic_dataset_info()
    eda.analyze_position_distribution()
    eda.analyze_grid_vs_position()
    eda.analyze_team_performance()
    eda.analyze_driver_performance()
    eda.analyze_qualifying_performance()
    eda.analyze_seasonal_trends()
    
    # Create visualizations
    eda.create_visualizations(save_plots=True)
    
    # Generate summary report
    print("\n" + "="*60)
    print("SUMMARY REPORT")
    print("="*60)
    print(eda.generate_summary_report())


if __name__ == "__main__":
    main()
