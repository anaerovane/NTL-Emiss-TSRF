#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate
import logging
import os
from src.utils.helpers import get_figures_dir

# Single-purpose utilities for model evaluation and comparison.

def evaluate_all_models(test_df_with_pred, target_col):
    metrics = {}
    model_columns = [col for col in test_df_with_pred.columns if col.startswith('predicted_')]
    for col in model_columns:
        model_name = col.replace('predicted_', '')
        metrics[model_name] = {
            'r2': r2_score(test_df_with_pred[target_col], test_df_with_pred[col]),
            'mae': mean_absolute_error(test_df_with_pred[target_col], test_df_with_pred[col]),
            'rmse': np.sqrt(mean_squared_error(test_df_with_pred[target_col], test_df_with_pred[col])),
            'mape': np.mean(np.abs((test_df_with_pred[target_col] - test_df_with_pred[col]) / test_df_with_pred[target_col])) * 100
        }

    metrics_df = pd.DataFrame.from_dict(metrics, orient='index').sort_values('r2', ascending=False)

    logger = logging.getLogger('carbon_emission_analysis')
    best_model = metrics_df.index[0]
    log_text = "\n\n" + "=" * 80 + "\n" + "Model Comparison\n" + "=" * 80 + "\n\n"
    log_text += "Performance Metrics:\n"
    log_text += tabulate(metrics_df, headers='keys', tablefmt='grid', floatfmt='.4f') + "\n\n"
    log_text += f"Best Model: {best_model}\n"
    log_text += f"R² Score: {metrics_df.loc[best_model, 'r2']:.4f}\n"
    log_text += f"MAE: {metrics_df.loc[best_model, 'mae']:.4f}\n"
    log_text += f"RMSE: {metrics_df.loc[best_model, 'rmse']:.4f}\n"
    log_text += f"MAPE: {metrics_df.loc[best_model, 'mape']:.2f}%\n\n"
    log_text += "Model Comparison Results:\n"
    for model in metrics_df.index:
        if model == best_model:
            continue
        r2_diff = metrics_df.loc[best_model, 'r2'] - metrics_df.loc[model, 'r2']
        mae_diff = metrics_df.loc[model, 'mae'] - metrics_df.loc[best_model, 'mae']
        rmse_diff = metrics_df.loc[model, 'rmse'] - metrics_df.loc[best_model, 'rmse']
        mape_diff = metrics_df.loc[model, 'mape'] - metrics_df.loc[best_model, 'mape']
        pct_r2 = (r2_diff / metrics_df.loc[model, 'r2'] * 100) if metrics_df.loc[model, 'r2'] != 0 else 0.0
        pct_mae = (mae_diff / metrics_df.loc[model, 'mae'] * 100) if metrics_df.loc[model, 'mae'] != 0 else 0.0
        pct_rmse = (rmse_diff / metrics_df.loc[model, 'rmse'] * 100) if metrics_df.loc[model, 'rmse'] != 0 else 0.0
        pct_mape = (mape_diff / metrics_df.loc[best_model, 'mape'] * 100) if metrics_df.loc[best_model, 'mape'] != 0 else 0.0
        log_text += f"{best_model} vs {model}:\n"
        log_text += f"  R² Improvement: +{r2_diff:.4f} ({pct_r2:.2f}%)\n"
        log_text += f"  MAE Reduction: -{mae_diff:.4f} ({pct_mae:.2f}%)\n"
        log_text += f"  RMSE Reduction: -{rmse_diff:.4f} ({pct_rmse:.2f}%)\n"
        log_text += f"  MAPE Reduction: -{mape_diff:.2f}% ({pct_mape:.2f}%)\n\n"

    logger.info(log_text)
    return metrics_df

def generate_model_comparison_plots(test_df_with_pred, target_col):
    model_columns = [col for col in test_df_with_pred.columns if col.startswith('predicted_')]

    plt.figure(figsize=(12, 8))
    for col in model_columns:
        model_name = col.replace('predicted_', '')
        plt.scatter(test_df_with_pred[target_col], test_df_with_pred[col], alpha=0.7, label=model_name)

    min_val = min(test_df_with_pred[target_col].min(), min([test_df_with_pred[col].min() for col in model_columns]))
    max_val = max(test_df_with_pred[target_col].max(), max([test_df_with_pred[col].max() for col in model_columns]))
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title('Actual vs Predicted')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(get_figures_dir(), 'model_comparison_scatter.png'))

    plt.figure(figsize=(12, 8))
    for col in model_columns:
        model_name = col.replace('predicted_', '')
        residuals = test_df_with_pred[target_col] - test_df_with_pred[col]
        plt.scatter(test_df_with_pred[col], residuals, alpha=0.7, label=model_name)

    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.xlabel('Predicted')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(get_figures_dir(), 'model_comparison_residuals.png'))

    logger = logging.getLogger('carbon_emission_analysis')
    logger.info("\n\n" + "=" * 80 + "\n" + "Model Comparison Plots\n" + "=" * 80 + "\n\n"
                + f"Scatter Plot: {os.path.join(get_figures_dir(), 'model_comparison_scatter.png')}\n"
                + f"Residual Plot: {os.path.join(get_figures_dir(), 'model_comparison_residuals.png')}\n")

def generate_feature_importance(test_df_with_pred, target_col):
    features = ['light_intensity', 'lat', 'lon']
    correlations = test_df_with_pred[features + [target_col]].corr()[target_col].drop(target_col)
    logger = logging.getLogger('carbon_emission_analysis')
    lines = [f"{feature}: {corr:.4f}" for feature, corr in correlations.items()]
    logger.info("\n\n" + "=" * 80 + "\n" + "Feature Importance Analysis\n" + "=" * 80 + "\n\n"
                + "Feature Correlations with Target:\n" + "\n".join(lines) + "\n")