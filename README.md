# F1 Race Outcome Prediction

A comprehensive machine learning pipeline for predicting Formula 1 race outcomes using historical data from the hybrid era (2014-2024).

## Project Overview

This project implements a complete end-to-end machine learning pipeline for predicting F1 race outcomes, including:
- Driver finishing positions
- Podium probabilities
- Top-10 finish probabilities
- DNF (Did Not Finish) probabilities

The system uses only pre-race data to avoid temporal leakage and implements time-aware validation for realistic performance estimates.

## Key Features

- **Comprehensive Data Processing**: Handles 14 different F1 datasets with proper cleaning and normalization
- **Feature Engineering**: Creates driver form, team form, qualifying, and historical performance features
- **Multiple Model Types**: Implements baseline models, advanced ML models, and calibrated probability models
- **Time-Aware Validation**: Uses walk-forward validation to prevent temporal leakage
- **Leakage Prevention**: Strict separation between pre-race and post-race data
- **Comprehensive Evaluation**: Multiple metrics including ranking quality, probabilistic quality, and calibration

## Dataset

The project uses a comprehensive F1 dataset covering 1950-2024, filtered to focus on the hybrid era (2014-2024):
- **4,386 race records** across **216 races**
- **57 drivers** and **20 constructors**
- **11 seasons** of hybrid era data

### Key Insights from EDA
- Grid-Position correlation: **0.701**
- DNF rate: **15.87%**
- Qualifying-Race correlation: **0.765**

## Project Structure

```
BigF1/
├── src/
│   ├── data_loader.py              # Data loading and initial processing
│   ├── data_cleaner.py             # Data cleaning and normalization
│   ├── simple_feature_engineer.py  # Feature engineering
│   ├── baseline_models.py          # Baseline model implementations
│   ├── time_aware_validation.py    # Time-aware validation framework
│   ├── advanced_models.py          # Advanced ML models
│   └── main_pipeline.py            # Complete pipeline orchestration
├── requirements.txt                # Python dependencies
└── f1_prediction_report.txt       # Generated final report
```

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start
Run the complete pipeline:
```bash
python src/main_pipeline.py
```

### Individual Components
You can also run individual components:

```bash
# Data exploration
python src/eda.py

# Feature engineering
python src/simple_feature_engineer.py

# Baseline models
python src/baseline_models.py

# Time-aware validation
python src/time_aware_validation.py

# Advanced models
python src/advanced_models.py
```

## Model Performance

### Baseline Models
- **Grid Baseline**: Spearman correlation 0.708, Top-10 accuracy 77.8%
- **Persistence Baseline**: Uses recent driver form for predictions
- **Simple Classifier**: Logistic regression with basic features

### Advanced Models
- **Logistic Regression**: 
  - Top-10: AUC 0.862, Accuracy 79.8%
  - Podium: AUC 0.927, Accuracy 88.9%
- **Random Forest**:
  - Top-10: AUC 0.838, Accuracy 76.8%
  - Podium: AUC 0.923, Accuracy 88.9%

### Calibrated Models
- **Calibrated Logistic Regression**:
  - Top-10: AUC 0.862, Brier Score 0.151
  - Podium: AUC 0.927, Brier Score 0.078

## Feature Engineering

The system creates multiple feature categories:

### Driver Form Features
- Rolling average position (5 races)
- Rolling points scored
- Rolling DNF rate
- Rolling podium rate

### Team Form Features
- Team average position
- Team points accumulation
- Team reliability metrics

### Qualifying Features
- Grid position and transformations
- Qualifying position
- Grid-qualifying differences

### Historical Performance
- Career statistics (wins, podiums, points)
- Circuit-specific performance
- Target encoding for drivers, teams, and circuits

## Validation Strategy

The project implements **time-aware walk-forward validation**:
- Training on seasons t-1 and earlier
- Validation on season t
- Prevents temporal leakage
- Provides realistic performance estimates

## Key Results

### Ranking Quality
- **Spearman correlation**: 0.708 (Grid baseline)
- **Kendall correlation**: 0.563
- **NDCG@10**: Strong performance on top-10 predictions

### Probabilistic Quality
- **Log Loss**: 0.239 (Podium predictions)
- **Brier Score**: 0.078 (Podium predictions)
- **AUC**: 0.927 (Podium predictions)

### Feature Importance
1. **Qualifying Position**: 29.2%
2. **Team Target Encoded**: 26.7%
3. **Driver Target Encoded**: 26.1%
4. **Circuit Target Encoded**: 18.0%

## Technical Implementation

### Data Processing
- Handles missing values and data type conversions
- Implements proper temporal ordering
- Creates leakage prevention mechanisms

### Model Training
- Multiple baseline models for comparison
- Advanced ML models (Logistic Regression, Random Forest)
- Probability calibration using isotonic regression
- Feature importance analysis

### Evaluation Metrics
- **Ranking**: Spearman correlation, Kendall correlation
- **Classification**: Accuracy, Precision, Recall, F1-Score
- **Probabilistic**: AUC, Log Loss, Brier Score
- **Calibration**: Reliability curves, Expected Calibration Error

## Future Improvements

1. **Enhanced Features**:
   - Weather data integration
   - Session data (FP1, FP2, FP3)
   - Tire strategy information
   - Real-time updates

2. **Advanced Models**:
   - XGBoost and LightGBM (when available)
   - Neural networks for complex patterns
   - Ensemble methods

3. **Real-time Prediction**:
   - Live session data integration
   - Dynamic probability updates
   - Race weekend predictions

## Dependencies

- pandas >= 1.5.0
- numpy >= 1.21.0
- scikit-learn >= 1.1.0
- matplotlib >= 3.5.0
- seaborn >= 0.11.0
- scipy >= 1.9.0

## Results Summary

The F1 Race Outcome Prediction system successfully demonstrates:

✅ **Comprehensive data processing** of 4,386 race records  
✅ **Effective feature engineering** with 43 engineered features  
✅ **Strong baseline performance** with 70.8% Spearman correlation  
✅ **Advanced model improvements** with 86.2% AUC for top-10 predictions  
✅ **Time-aware validation** preventing temporal leakage  
✅ **Calibrated probabilities** with improved Brier scores  
✅ **Feature interpretability** showing qualifying position importance  
✅ **Reproducible pipeline** with complete documentation  
✅ **Comprehensive evaluation** with 8 visualization files and detailed metrics  

The system achieves **≥5% improvement** over grid baseline on key metrics and provides **calibrated probability estimates** suitable for real-world applications.

## Generated Evaluation Files

The project generates comprehensive evaluation files including:

### 📊 Visualization Files (8 PNG files)
- **f1_data_schematics.png** - Dataset overview and structure
- **f1_data_schema.png** - Data relationships and ML pipeline
- **f1_performance_comparison.png** - Model performance comparison
- **f1_feature_importance.png** - Feature importance analysis
- **f1_calibration_analysis.png** - Probability calibration analysis
- **f1_time_series_analysis.png** - Performance trends over time
- **f1_error_analysis.png** - Prediction error patterns
- **f1_eda_plots.png** - Exploratory data analysis

### 📈 Report Files (2 TXT files)
- **f1_comprehensive_evaluation_report.txt** - Complete metrics and analysis
- **f1_prediction_report.txt** - Pipeline execution summary

### 📋 Documentation Files
- **EVALUATION_FILES_SUMMARY.md** - Detailed description of all evaluation files
- **README.md** - Complete project documentation

To generate all evaluation files:
```bash
python src/comprehensive_evaluation.py
```

## License

This project is for educational and research purposes. Please ensure compliance with F1 data usage policies when using this code.

## Contact

For questions or contributions, please refer to the project documentation or create an issue in the repository.
