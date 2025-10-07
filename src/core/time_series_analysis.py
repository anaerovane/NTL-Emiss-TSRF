#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.stattools import ccf

# Time-series utilities for consistency checks and cross-correlation.

def temporal_consistency_check(df, target_col='carbon_emissions', feature_col='light_intensity', prediction_year=2022):
    yearly_results = []
    for year in sorted(df['year'].unique()):
        if year == prediction_year:
            continue
        year_df = df[df['year'] == year]
        X = year_df[[feature_col]]
        y = year_df[target_col]
        model = LinearRegression()
        model.fit(X, y)
        r2 = model.score(X, y)
        coef = model.coef_[0]
        yearly_results.append({'year': year, 'r2': r2, 'coefficient': coef})
    return pd.DataFrame(yearly_results)

def plot_temporal_consistency(df_consistency, output_path='figure_0_temporal_consistency.png'):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    fig.suptitle('Temporal Consistency Check: Nighttime Lights vs. Carbon Emissions (2013-2021)', fontsize=16, weight='bold')
    sns.lineplot(data=df_consistency, x='year', y='coefficient', ax=ax1, marker='o', color='b')
    ax1.set_title('Coefficient of "Light Intensity" in Annual Cross-Sectional Regressions', fontsize=14)
    ax1.set_ylabel('Regression Coefficient')
    ax1.grid(True, linestyle=':')
    sns.lineplot(data=df_consistency, x='year', y='r2', ax=ax2, marker='o', color='r')
    ax2.set_title('Goodness of Fit (R²) of Annual Cross-Sectional Regressions', fontsize=14)
    ax2.set_ylabel('R-squared (R²)')
    ax2.set_xlabel('Year')
    ax2.grid(True, linestyle=':')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Temporal consistency plot saved to {output_path}")

def run_granger_causality(data_series_x, data_series_y, max_lags=2, test='ssr_chi2test'):
    from statsmodels.tsa.stattools import grangercausalitytests
    from statsmodels.tools.sm_exceptions import InfeasibleTestError
    df_temp = pd.DataFrame({'x': data_series_x, 'y': data_series_y}).dropna()
    if df_temp['x'].std() < 1e-6 or df_temp['y'].std() < 1e-6 or len(df_temp) < max_lags + 3:
        return None
    df_temp_diff = df_temp.diff().dropna()
    if len(df_temp_diff) < max_lags + 2:
        return None
    if df_temp_diff['x'].std() < 1e-9 or df_temp_diff['y'].std() < 1e-9:
        return None
    try:
        gc_result = grangercausalitytests(df_temp_diff[['y', 'x']], maxlag=max_lags, verbose=False)
        p_value = gc_result[max_lags][0][test][1]
        return p_value
    except (ValueError, np.linalg.LinAlgError, InfeasibleTestError):
        return None

def analyze_cross_correlation(df_panel, output_path='figure_6_cross_correlation.png'):
    df_ts_analysis = df_panel.pivot_table(index='year', columns='plant_id', values=['generation', 'carbon_emissions', 'light_intensity'])
    avg_ccf = np.zeros(df_ts_analysis.shape[0])
    num_plants_for_ccf = 0
    for plant_id in df_ts_analysis.columns.levels[1]:
        series_light = df_ts_analysis['light_intensity'][plant_id].dropna()
        series_carbon = df_ts_analysis['carbon_emissions'][plant_id].dropna()
        if (len(series_light) == len(series_carbon) and len(series_light) > 1 and 
            series_light.std() > 1e-6 and series_carbon.std() > 1e-6):
            ccf_val = ccf(series_light.values, series_carbon.values)
            if not np.isnan(ccf_val).any():
                avg_ccf += ccf_val[:len(avg_ccf)]
                num_plants_for_ccf += 1
    if num_plants_for_ccf > 0:
        avg_ccf /= num_plants_for_ccf
        plt.figure(figsize=(10, 6))
        plt.stem(np.arange(len(avg_ccf)), avg_ccf, basefmt=" ")
        plt.title('Average Cross-Correlation Function (Nighttime Lights vs. Carbon Emissions)', fontsize=16, weight='bold')
        plt.xlabel('Lag (Years)', fontsize=12)
        plt.ylabel('Cross-Correlation Coefficient', fontsize=12)
        plt.grid(True, linestyle=':')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Cross-correlation plot saved to {output_path}")
        return True
    else:
        print("Not enough plant data to calculate the cross-correlation function.")
        return False