#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# Set font support for international characters
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False

# Main script for carbon emission analysis.
# Orchestrates data loading, model training, and evaluation.
# Generates visualizations and performance reports.

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.data_loader import load_data, get_benchmark_data
from src.core.time_series_analysis import (
    temporal_consistency_check, plot_temporal_consistency, 
    analyze_cross_correlation
)
from src.core.models import (
    train_lstm_model, predict_with_lstm, load_lstm_model,
    train_panel_fixed_effects_model, predict_with_panel_model, load_panel_model,
    train_arima_model, predict_with_arima, load_arima_model,
    train_random_forest_model, predict_with_random_forest, load_random_forest_model
)
from src.core.evaluation import (
    evaluate_model_performance, aggregate_results_by_province,
    compare_with_benchmark, save_results_to_csv, generate_performance_report
)
from src.core.model_evaluation import (
    evaluate_all_models, generate_model_comparison_plots, generate_feature_importance
)
from src.visualization.visualization import (
    plot_model_performance, plot_error_distribution,
    plot_provincial_comparison, plot_model_comparison,
    create_model_performance_dashboard, create_model_comparison_dashboard, plot_geospatial_analysis
)
from src.utils.helpers import (
    setup_environment, ensure_dir, print_section_header,
    print_dataframe_info, get_data_dir, get_output_dir,
    get_figures_dir, get_results_dir, get_models_dir, get_logs_dir, load_config
)
from src.utils.logger import setup_logger, log_model_performance, log_training_status

def main():
    # Setup logging
    logger = setup_logger()
    logger.info("=== Carbon Emission Analysis System Started ===")
    
    config = load_config()
    
    # Apply font settings from config file
    if 'visualization' in config and 'font' in config['visualization']:
        plt.rcParams['font.sans-serif'] = [config['visualization']['font'], 'DejaVu Sans', 'Arial', 'Liberation Sans']
    
    setup_environment()
    print_section_header(config.get('project_name', "Carbon Emission Analysis System"))
    
    ensure_dir(get_data_dir())
    ensure_dir(get_figures_dir())
    ensure_dir(get_results_dir())
    ensure_dir(get_models_dir())
    ensure_dir(get_logs_dir())
    
    generation_file = os.path.join(get_data_dir(), config['data_paths']['generation_file'])
    light_file = os.path.join(get_data_dir(), config['data_paths']['light_file'])
    
    if not os.path.exists(generation_file) or not os.path.exists(light_file):
        print("Data files not found, attempting to copy...")
        import shutil
        src_generation_file = config['data_paths']['src_generation_file']
        src_light_file = config['data_paths']['src_light_file']
        shutil.copy2(src_generation_file, generation_file)
        shutil.copy2(src_light_file, light_file)
        print("Data files copied successfully.")
    
    print_section_header("Data Loading and Preprocessing")
    train_df, test_df, df_panel = load_data(generation_file, light_file)
    if train_df is None or test_df is None or df_panel is None:
        print("Data loading failed. Exiting program.")
        return
    print_dataframe_info(train_df, "Training Data")
    print_dataframe_info(test_df, "Test Data")
    
    print_section_header("Temporal Consistency Check")
    df_consistency = temporal_consistency_check(df_panel)
    plot_temporal_consistency(df_consistency, os.path.join(get_figures_dir(), 'temporal_consistency.png'))
    
    print_section_header("Cross-Correlation Analysis")
    analyze_cross_correlation(df_panel, os.path.join(get_figures_dir(), 'cross_correlation.png'))
    
    print_section_header("Model Training and Prediction")
    logger.info("Starting model training and prediction phase")
    
    num_plants = df_panel['plant_id'].nunique()
    
    # Try to load LSTM model, train if not exists
    lstm_model, scalers_X, scaler_y, lstm_loaded = load_lstm_model()
    if not lstm_loaded:
        log_training_status(logger, "LSTM", "Training started")
        lstm_model, scalers_X, scaler_y = train_lstm_model(train_df, 'carbon_emissions', num_plants)
        log_training_status(logger, "LSTM", "Training completed")
    else:
        log_training_status(logger, "LSTM", "Model loaded successfully")
    
    test_df_with_lstm = predict_with_lstm(lstm_model, test_df, scalers_X, scaler_y, train_df, 'carbon_emissions')
    
    # Try to load panel model, train if not exists
    panel_model, panel_loaded = load_panel_model()
    if not panel_loaded:
        log_training_status(logger, "Panel Fixed Effects", "Training started")
        panel_model = train_panel_fixed_effects_model(train_df)
        log_training_status(logger, "Panel Fixed Effects", "Training completed")
    else:
        log_training_status(logger, "Panel Fixed Effects", "Model loaded successfully")
    
    test_df_with_panel = predict_with_panel_model(panel_model, test_df, train_df)
    
    # Try to load ARIMA model, train if not exists
    arima_model, arima_loaded = load_arima_model()
    if not arima_loaded:
        log_training_status(logger, "ARIMA", "Training started")
        arima_model = train_arima_model(train_df, 'carbon_emissions')
        log_training_status(logger, "ARIMA", "Training completed")
    else:
        log_training_status(logger, "ARIMA", "Model loaded successfully")
    
    test_df_with_arima = predict_with_arima(arima_model, test_df, 'carbon_emissions')
    
    # Try to load random forest model, train if not exists
    random_forest_model, rf_loaded = load_random_forest_model()
    if not rf_loaded:
        log_training_status(logger, "Random Forest", "Training started")
        random_forest_model = train_random_forest_model(train_df, 'carbon_emissions')
        log_training_status(logger, "Random Forest", "Training completed")
    else:
        log_training_status(logger, "Random Forest", "Model loaded successfully")
    
    test_df_with_random_forest = predict_with_random_forest(random_forest_model, test_df, 'carbon_emissions')
    
    test_df_final = test_df_with_lstm.copy()
    test_df_final = pd.merge(test_df_final, test_df_with_panel[['plant_id', 'carbon_emissions_pred_panel']], on='plant_id', how='left')
    test_df_final = pd.merge(test_df_final, test_df_with_arima[['plant_id', 'predicted_arima']], on='plant_id', how='left')
    test_df_final = pd.merge(test_df_final, test_df_with_random_forest[['plant_id', 'predicted_random_forest']], on='plant_id', how='left')
    
    print_section_header("Model Performance Evaluation")
    test_df_final.rename(columns={
        'carbon_emissions_pred': 'predicted_lstm',
        'carbon_emissions_pred_panel': 'predicted_panel'
    }, inplace=True)
    
    metrics_df = evaluate_all_models(test_df_final, 'carbon_emissions')
    print("Model Performance Comparison:")
    print(metrics_df)
    generate_model_comparison_plots(test_df_final, 'carbon_emissions')
    generate_feature_importance(test_df_final, 'carbon_emissions')
    
    print_section_header("Province-Level Results")
    province_results_lstm = aggregate_results_by_province(test_df_final, 'carbon_emissions', 'predicted_lstm')
    benchmark_data = get_benchmark_data(df_panel)
    comparison_lstm = compare_with_benchmark(province_results_lstm, benchmark_data)
    
    save_results_to_csv(test_df_final, os.path.join(get_results_dir(), 'plant_level_predictions.csv'))
    save_results_to_csv(comparison_lstm, os.path.join(get_results_dir(), 'province_level_lstm_comparison.csv'))
    
    lstm_metrics = evaluate_model_performance(test_df_final['carbon_emissions'], test_df_final['predicted_lstm'], 'LSTM')
    panel_metrics = evaluate_model_performance(test_df_final['carbon_emissions'], test_df_final['predicted_panel'], 'Panel Fixed Effects')
    arima_metrics = evaluate_model_performance(test_df_final['carbon_emissions'], test_df_final['predicted_arima'], 'ARIMA')
    random_forest_metrics = evaluate_model_performance(test_df_final['carbon_emissions'], test_df_final['predicted_random_forest'], 'RandomForest')
    
    # Log model performance
    log_model_performance(logger, "LSTM", lstm_metrics)
    log_model_performance(logger, "Panel Fixed Effects", panel_metrics)
    log_model_performance(logger, "ARIMA", arima_metrics)
    log_model_performance(logger, "Random Forest", random_forest_metrics)
    
    metrics_list = [lstm_metrics, panel_metrics, arima_metrics, random_forest_metrics]
    performance_report = generate_performance_report(metrics_list)
    
    # Save performance report
    report_path = os.path.join(get_results_dir(), 'performance_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(performance_report)
    logger.info(f"Performance report saved to: {report_path}")
    print(performance_report)
    
    print_section_header("Results Visualization")
    plot_model_performance(test_df_final['carbon_emissions'], test_df_final['predicted_lstm'], lstm_metrics['r2'], 'LSTM', os.path.join(get_figures_dir(), 'lstm_performance.png'))
    plot_model_performance(test_df_final['carbon_emissions'], test_df_final['predicted_panel'], panel_metrics['r2'], 'Panel Fixed Effects', os.path.join(get_figures_dir(), 'panel_performance.png'))
    plot_model_performance(test_df_final['carbon_emissions'], test_df_final['predicted_arima'], arima_metrics['r2'], 'ARIMA', os.path.join(get_figures_dir(), 'arima_performance.png'))
    plot_model_performance(test_df_final['carbon_emissions'], test_df_final['predicted_random_forest'], random_forest_metrics['r2'], 'RandomForest', os.path.join(get_figures_dir(), 'random_forest_performance.png'))
    plot_error_distribution(test_df_final['predicted_lstm'] - test_df_final['carbon_emissions'], 'LSTM', os.path.join(get_figures_dir(), 'lstm_error_distribution.png'))
    plot_provincial_comparison(province_results_lstm, os.path.join(get_figures_dir(), 'provincial_comparison_lstm.png'))
    plot_model_comparison(metrics_list, os.path.join(get_figures_dir(), 'model_comparison.png'))
    create_model_performance_dashboard(comparison_lstm, 'predicted_lstm', 'LSTM', os.path.join(get_figures_dir(), 'model_performance_dashboard.png'))
    create_model_comparison_dashboard(metrics_list, os.path.join(get_figures_dir(), 'model_comparison_dashboard.png'))
    plot_geospatial_analysis(province_results_lstm, df_panel, os.path.join(get_figures_dir(), 'geospatial_analysis.png'))
    
    print_section_header("Analysis Complete")
    logger.info("=== Analysis Complete ===")
    logger.info(f"All results saved to: {get_output_dir()}")
    logger.info(f"Model files saved to: {get_models_dir()}")
    logger.info(f"Log files saved to: {get_logs_dir()}")
    print(f"All results have been saved to the {get_output_dir()} directory")

if __name__ == "__main__":
    main()