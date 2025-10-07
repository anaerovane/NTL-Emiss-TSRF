#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import logging

# Unified evaluation utilities; logs are emitted via the project logger.


def compute_metrics(actual, predicted):
    """Compute a consistent set of metrics used by the pipeline and visualizations.

    Returns a dict with keys: r2, mae, rmse, mape (MAPE in percent).
    NOTE: this uses the same formula as the original report generator to
    guarantee identical numbers between report and visuals.
    """
    # ensure arrays
    a = np.asarray(actual)
    p = np.asarray(predicted)

    # R2, MAE, RMSE
    try:
        r2 = r2_score(a, p)
    except Exception:
        r2 = np.nan
    try:
        mae = mean_absolute_error(a, p)
    except Exception:
        mae = np.nan
    try:
        rmse = np.sqrt(mean_squared_error(a, p))
    except Exception:
        rmse = np.nan

    # MAPE: keep original implementation (may produce inf if actual==0); this
    # guarantees consistency with existing performance_report.txt contents.
    with np.errstate(divide='ignore', invalid='ignore'):
        try:
            mape = np.mean(np.abs((a - p) / a)) * 100
        except Exception:
            mape = np.nan

    return {
        'r2': r2,
        'mae': mae,
        'rmse': rmse,
        'mape': mape
    }

def evaluate_model_performance(actual, predicted, model_name):
    # Use the unified compute_metrics to ensure identical metric implementations
    basic = compute_metrics(actual, predicted)
    metrics = {
        'model_name': model_name,
        'r2': basic['r2'],
        'mae': basic['mae'],
        'rmse': basic['rmse'],
        'mape': basic['mape']
    }
    logger = logging.getLogger('carbon_emission_analysis')
    logger.info(
        f"Model: {model_name}\n"
        f"  R²: {metrics['r2']:.4f}\n"
        f"  MAE: {metrics['mae']:.4f}\n"
        f"  RMSE: {metrics['rmse']:.4f}\n"
        f"  MAPE: {metrics['mape']:.2f}%\n"
    )
    return metrics

def aggregate_results_by_province(test_df_with_pred, target_col, pred_col):
    province_results = (
        test_df_with_pred.groupby('province')
        .agg({target_col: 'sum', pred_col: 'sum'})
        .reset_index()
    )
    province_results['relative_error'] = (
        (province_results[pred_col] - province_results[target_col]) /
        province_results[target_col] * 100
    )
    province_results['absolute_error'] = (
        province_results[pred_col] - province_results[target_col]
    )
    logger = logging.getLogger('carbon_emission_analysis')
    logger.info(
        "Province-wise Aggregated Results\n"
        + "=" * 50 + "\n"
        + province_results.to_string() + "\n"
    )
    return province_results

def compare_with_benchmark(province_results, benchmark_data):
    """Compare model predictions with benchmark data."""
    comparison = pd.merge(
        province_results, 
        benchmark_data, 
        on='province', 
        how='inner'
    )
    
    comparison['benchmark_relative_error'] = (
        (comparison['predicted_lstm'] - comparison['benchmark_carbon_emissions']) /
        comparison['benchmark_carbon_emissions'] * 100
    )
    
    comparison['benchmark_absolute_error'] = (
        comparison['predicted_lstm'] - comparison['benchmark_carbon_emissions']
    )
    
    logger = logging.getLogger('carbon_emission_analysis')
    logger.info(
        "Comparison with Computed Benchmark Data\n"
        + "=" * 50 + "\n"
        + comparison.to_string() + "\n"
    )
    return comparison

def save_results_to_csv(df, file_path):
    df.to_csv(file_path, index=False)
    logger = logging.getLogger('carbon_emission_analysis')
    logger.info(f"Results saved to {file_path}")

def generate_performance_report(metrics_list):
    # Keep output concise while preserving key metrics
    sorted_metrics = sorted(metrics_list, key=lambda x: x['r2'], reverse=True)
    report = "Model Performance Report\n" + "=" * 50 + "\n\n"
    for i, m in enumerate(sorted_metrics):
        report += (
            f"Model {i+1}: {m['model_name']}\n"
            f"  R²: {m['r2']:.4f}\n"
            f"  MAE: {m['mae']:.4f}\n"
            f"  RMSE: {m['rmse']:.4f}\n"
            f"  MAPE: {m['mape']:.2f}%\n\n"
        )
    best_model = sorted_metrics[0]['model_name']
    report += f"Best Model: {best_model} (R² = {sorted_metrics[0]['r2']:.4f})\n"
    logger = logging.getLogger('carbon_emission_analysis')
    logger.info(report)
    return report