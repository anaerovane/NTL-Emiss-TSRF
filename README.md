# TSRF-Transformer: Two-Stage Residual Fitting with Spatial-Aware Transformer Framework

## Project Overview

This is a complete research solution for thermal power plant electricity generation prediction and carbon emission estimation. The project implements an innovative Two-Stage Residual Fitting (TSRF) approach, combining economic baseline models with deep learning enhancement techniques to more accurately predict electricity generation from thermal power plants.

## Core Methodology

1. **Stage 1 - Economic Baseline**: Use Two-Way Fixed Effects (TWFE) models to capture linear and basic structural effects in the data, and extract unexplained residuals.
2. **Stage 2 - Deep Learning Enhancement**: Use a spatial-informed Transformer model specifically designed to learn complex nonlinear, spatio-temporal residual patterns from Stage 1.
3. **Final Prediction**: TWFE prediction + Transformer residual prediction.

## Project Structure

```
├── config.py              # Configuration parameters and constants
├── utils.py               # Utility functions (evaluation metrics, data processing, etc.)
├── models.py              # Model definitions (SpatioTemporalTransformer, etc.)
├── data_processing.py     # Data loading and preprocessing
├── main.py                # Main script implementing the complete workflow
├── visualization.py       # Visualization functionality module
├── visualize_results.py   # Visualization entry script
├── requirements.txt       # Project dependencies
├── thermal_power_generation_data.csv        # Thermal power plant capacity data
└── thermal_power_light_intensity_data.csv   # Thermal power plant light intensity data
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Run Main Model Training and Evaluation

```bash
python main.py
```

This executes the complete workflow, including data loading, preprocessing, baseline model fitting, TSRF-Transformer model training, and result saving.

### 2. Run Visualization Analysis

```bash
python visualize_results.py
```

This loads saved models and result data, generating various visualization charts including performance comparison, error analysis, time series decomposition, attention mechanism analysis, and geospatial analysis.

## Data Description

The project uses two main data files:
- `thermal_power_generation_data.csv`: Contains thermal power plant capacity, coordinates, and multi-year electricity generation data
- `thermal_power_light_intensity_data.csv`: Contains thermal power plant light intensity data

## Output Results

After running the main script, the following output files will be generated:
- `df_results.csv`: Model performance evaluation results
- `df_final_predictions.csv`: Data table containing all model predictions
- `train_df_for_viz.csv`: Training data for visualization
- `tsrf_model_statedict.pth`: Trained TSRF-Transformer model weights
- `scalers.pkl`: Scalers for data inverse transformation
- `X_transformer_tensor.pt`: Input data for the Transformer model

After running the visualization script, multiple chart files (PNG format) will be generated, including performance comparison charts, prediction error distribution charts, time series decomposition charts, attention heatmaps, and geospatial analysis charts.

## Technical Features

- **Multi-model comparison**: Implements comparative analysis of Pooled OLS, Two-Way Fixed Effects (TWFE), Gradient Boosting, and TSRF-Transformer models
- **Spatial awareness**: Transformer model incorporates spatial coordinate information to capture geographic spatial correlations
- **Temporal attention mechanism**: Model can learn dependencies between different years and capture time series features
- **Comprehensive evaluation system**: Uses multiple metrics including R², RMSE, MAE, and sMAPE to evaluate model performance
- **Rich visualization**: Provides various visualization charts to intuitively display model performance and analysis results
- **Carbon emission estimation**: Calculates and visualizes carbon emissions across provinces based on predicted electricity generation

## Notes

- Running the visualization script requires running the main script first to generate necessary intermediate files
- Some geospatial visualizations require internet connection for loading China map data
- Training the TSRF-Transformer model may require significant computational resources; GPU environment is recommended to accelerate training