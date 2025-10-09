# Carbon Emission Analysis System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)]()

A comprehensive carbon emission analysis and prediction system using machine learning techniques. This project provides tools for data processing, model training, prediction, and visualization of carbon emission data.
## Author

Wuzheng Dong, Bojia Guo

## 🚀 Features

- **Multi-Model Support**: LSTM, ARIMA, and Random Forest models for carbon emission prediction
- **Data Processing**: Comprehensive data cleaning, preprocessing, and feature engineering
- **Advanced Visualization**: Academic-style charts, dashboards, and performance metrics
- **Model Persistence**: Save and load trained models for reuse
- **Comprehensive Logging**: Detailed logging system for monitoring and debugging
- **Professional Reports**: Generate detailed analysis reports with visualizations

## 📁 Project Structure

```
carbon_emission_analysis_oss/
├── data/                          # Data directory
│   ├── raw/                       # Raw data files
│   ├── processed/                 # Processed data files
│   └── predictions/               # Prediction results
├── models/                        # Trained model files
│   ├── lstm/                      # LSTM model files
│   ├── arima/                     # ARIMA model files
│   └── random_forest/             # Random Forest model files
├── outputs/                       # Output files
│   ├── charts/                    # Generated charts
│   ├── reports/                   # Analysis reports
│   └── logs/                      # Log files
├── src/                           # Source code
│   ├── core/                      # Core functionality
│   │   ├── data_processor.py      # Data processing utilities
│   │   └── models.py              # Machine learning models
│   ├── utils/                     # Utility functions
│   │   ├── config.py              # Configuration settings
│   │   └── logger.py              # Logging utilities
│   └── visualization/             # Visualization modules
│       └── visualization.py       # Chart generation
├── main.py                        # Main execution script
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd carbon_emission_analysis_oss
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**
   ```bash
   python main.py --help
   ```

## 📊 Usage

### Basic Usage

Run the complete analysis pipeline:

```bash
python main.py
```

### Advanced Options

The system supports various command-line options for customized analysis:

```bash
# Train specific models
python main.py --models lstm,arima

# Use custom data file
python main.py --data-file path/to/your/data.csv

# Generate specific visualizations
python main.py --visualize performance,comparison

# Enable verbose logging
python main.py --verbose
```

### Data Format

The system expects CSV data with the following structure:

```csv
Year,Province,GDP,Population,Energy_Consumption,Carbon_Emission
2010,Beijing,15000,20000000,50000,12000
2011,Beijing,16000,20500000,52000,12500
...
```

Required columns:
- `Year`: Time period
- `Province`: Geographic region
- `GDP`: Gross Domestic Product
- `Population`: Population count
- `Energy_Consumption`: Energy consumption data
- `Carbon_Emission`: Target variable for prediction

## 🤖 Models

### LSTM (Long Short-Term Memory)
- **Purpose**: Time series prediction with memory of long-term dependencies
- **Best for**: Sequential data with temporal patterns
- **Parameters**: Configurable hidden layers, sequence length, and epochs

### ARIMA (AutoRegressive Integrated Moving Average)
- **Purpose**: Statistical time series forecasting
- **Best for**: Data with trend and seasonal patterns
- **Parameters**: Auto-optimized (p,d,q) parameters

### Random Forest
- **Purpose**: Ensemble learning for robust predictions
- **Best for**: Non-linear relationships and feature importance analysis
- **Parameters**: Configurable number of trees and depth

## 📈 Visualization

The system generates various types of visualizations:

### Performance Charts
- Model accuracy metrics (R², MAE, RMSE, MAPE)
- Prediction vs. actual value comparisons
- Error distribution analysis

### Comparison Dashboards
- Multi-model performance comparison
- Provincial comparison analysis
- Time series trend visualization

### Academic-Style Reports
- Publication-ready charts with proper formatting
- Statistical significance indicators
- Comprehensive performance metrics

## ⚙️ Configuration

Modify `src/utils/config.py` to customize:

- Model hyperparameters
- Data processing options
- Visualization settings
- Output directories
- Logging levels

Example configuration:

```python
# Model settings
LSTM_EPOCHS = 100
LSTM_BATCH_SIZE = 32
SEQUENCE_LENGTH = 10

# Visualization settings
CHART_STYLE = 'academic'
FIGURE_SIZE = (12, 8)
DPI = 300

# Output settings
SAVE_MODELS = True
GENERATE_REPORTS = True
```

## 📝 Logging

The system provides comprehensive logging:

- **INFO**: General operation status
- **DEBUG**: Detailed execution information
- **WARNING**: Potential issues
- **ERROR**: Error conditions

Logs are saved to `outputs/logs/` with timestamps and can be configured for different verbosity levels.

## 🧪 Testing

Run the test suite to verify system functionality:

```bash
# Run all tests

## Model Building and Design

### Model Architecture

The system employs three primary models for carbon emission prediction:
1. **LSTM**: Captures temporal dependencies in sequential data.
2. **ARIMA**: Handles trend and seasonality in time series data.
3. **Random Forest**: Provides robust predictions for non-linear relationships.

### Design Philosophy
- **Modularity**: Each model is implemented as a standalone module for easy replacement or extension.
- **Scalability**: Supports large datasets with efficient preprocessing and parallel training.
- **Reproducibility**: Ensures consistent results through fixed random seeds and versioned dependencies.

### Key Insights
- **Feature Engineering**: Combines spatial and temporal features for enhanced prediction accuracy.
- **Hyperparameter Tuning**: Uses grid search and cross-validation to optimize model performance.
- **Error Analysis**: Provides detailed metrics and visualizations for model evaluation.
python -m pytest tests/

# Run specific test categories
python -m pytest tests/test_models.py
python -m pytest tests/test_visualization.py
```

## 📊 Performance Metrics

The system evaluates models using multiple metrics:

- **R² Score**: Coefficient of determination
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Square Error
- **MAPE**: Mean Absolute Percentage Error

### Development Guidelines

- Follow PEP 8 style guidelines
- Add docstrings to all functions and classes
- Include unit tests for new features
- Update documentation as needed
