#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# Lightweight visualizations using existing CSV outputs.

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.data_loader import get_benchmark_data
from src.visualization.visualization import (
    plot_model_performance, plot_error_distribution,
    plot_provincial_comparison, plot_model_comparison,
    create_model_performance_dashboard
)
from src.utils.helpers import (
    setup_environment, ensure_dir, print_section_header,
    get_results_dir, get_figures_dir
)

def main():
    setup_environment()
    print_section_header("Quick Visualization")
    ensure_dir(get_figures_dir())
    
    results_file = os.path.join(get_results_dir(), 'plant_level_predictions.csv')
    province_file = os.path.join(get_results_dir(), 'province_level_lstm_comparison.csv')
    if not os.path.exists(results_file) or not os.path.exists(province_file):
        print("Result files not found. Please run the full analysis pipeline first.")
        return
    
    results_df = pd.read_csv(results_file)
    province_df = pd.read_csv(province_file)

    # Use the exact same column names that the main pipeline saves.
    # main.py saves predictions into 'predicted_lstm' and 'predicted_panel'
    lstm_pred_col = 'predicted_lstm'
    panel_pred_col = 'predicted_panel'

    lstm_r2 = r2_score(results_df['carbon_emissions'], results_df[lstm_pred_col])
    panel_r2 = r2_score(results_df['carbon_emissions'], results_df[panel_pred_col])
    lstm_mae = np.mean(np.abs(results_df['carbon_emissions'] - results_df[lstm_pred_col]))
    panel_mae = np.mean(np.abs(results_df['carbon_emissions'] - results_df[panel_pred_col]))
    lstm_rmse = np.sqrt(np.mean((results_df['carbon_emissions'] - results_df[lstm_pred_col])**2))
    panel_rmse = np.sqrt(np.mean((results_df['carbon_emissions'] - results_df[panel_pred_col])**2))
    # MAPE: avoid division by zero by using np.where to set zeros to nan so they are ignored in the mean
    lstm_mape = np.nanmean(np.abs((results_df['carbon_emissions'] - results_df[lstm_pred_col]) / np.where(results_df['carbon_emissions'] == 0, np.nan, results_df['carbon_emissions']))) * 100
    panel_mape = np.nanmean(np.abs((results_df['carbon_emissions'] - results_df[panel_pred_col]) / np.where(results_df['carbon_emissions'] == 0, np.nan, results_df['carbon_emissions']))) * 100
    
    metrics_list = [
        {'model_name': 'LSTM', 'r2': lstm_r2, 'mae': lstm_mae, 'rmse': lstm_rmse, 'mape': lstm_mape},
        {'model_name': 'Panel Fixed Effects', 'r2': panel_r2, 'mae': panel_mae, 'rmse': panel_rmse, 'mape': panel_mape}
    ]
    
    print("Generating visualizations...")
    plot_model_performance(results_df['carbon_emissions'], results_df[lstm_pred_col], lstm_r2, 'LSTM', os.path.join(get_figures_dir(), 'lstm_performance.png'))
    plot_model_performance(results_df['carbon_emissions'], results_df[panel_pred_col], panel_r2, 'Panel Fixed Effects', os.path.join(get_figures_dir(), 'panel_performance.png'))
    plot_error_distribution(results_df[lstm_pred_col] - results_df['carbon_emissions'], 'LSTM', os.path.join(get_figures_dir(), 'lstm_error_distribution.png'))
    plot_provincial_comparison(province_df, os.path.join(get_figures_dir(), 'provincial_comparison_lstm.png'))
    plot_model_comparison(metrics_list, os.path.join(get_figures_dir(), 'model_comparison.png'))
    # create_model_performance_dashboard expects (df_results, best_model_col, best_model_name, output_path)
    create_model_performance_dashboard(province_df, lstm_pred_col, 'LSTM', os.path.join(get_figures_dir(), 'dashboard.png'))
    
    print_section_header("Visualization Completed")
    print(f"All visualizations saved to {get_figures_dir()}")

if __name__ == "__main__":
    main()