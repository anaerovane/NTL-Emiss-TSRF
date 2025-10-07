#!/usr/bin/env python
# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import warnings
from src.utils.helpers import load_config

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

def load_data(generation_file_path, light_file_path):
    """Load and preprocess data for carbon emission analysis.
    Combines generation and light intensity data.
    Calculates emissions using provincial factors."""
    try:
        config = load_config()
        
        df_generation_wide = pd.read_csv(generation_file_path, index_col=0, encoding='gbk')
        df_light_wide = pd.read_csv(light_file_path, index_col=0, encoding='gbk')

        id_vars_gen = ['纬度', '经度', '省份']
        value_vars_gen = [f'{year}年实际发电量' for year in range(2013, 2023)]
        df_generation_long = df_generation_wide.reset_index().rename(columns={'index': 'plant_id_str'}).melt(
            id_vars=id_vars_gen + ['plant_id_str'], 
            value_vars=value_vars_gen, 
            var_name='year_str', 
            value_name='generation'
        )
        df_generation_long['year'] = df_generation_long['year_str'].str.extract(r'(\d{4})').astype(int)

        correct_light_cols_map = {f'light{year}': f'light_{year}' for year in range(2013, 2023)}
        df_light_wide.rename(columns=correct_light_cols_map, inplace=True)
        
        value_vars_light = [f'light_{year}' for year in range(2013, 2023)]
        df_light_long = df_light_wide.reset_index().rename(columns={'index': 'plant_id_str'}).melt(
            id_vars=['plant_id_str'], 
            value_vars=value_vars_light, 
            var_name='year_str', 
            value_name='light_intensity'
        )
        df_light_long['year'] = df_light_long['year_str'].str.extract(r'(\d{4})').astype(int)
        
        df_panel = pd.merge(df_generation_long, df_light_long, on=['plant_id_str', 'year'])
        df_panel.rename(columns={'纬度': 'lat', '经度': 'lon', '省份': 'province'}, inplace=True)
        df_panel.dropna(inplace=True)
        df_panel['province'] = df_panel['province'].str.replace('省|市|自治区|维吾尔|壮族|回族|特别行政区', '', regex=True)

        # 使用省级电力平均二氧化碳排放因子数据
        EMISSION_FACTORS_PROVINCE = config['data_constants']['emission_factors_province']
        
        # 直接使用省级排放因子
        df_panel['emission_factor_g_kwh'] = df_panel['province'].map(EMISSION_FACTORS_PROVINCE) * 1000  # 转换为g/kWh
        df_panel.dropna(subset=['emission_factor_g_kwh'], inplace=True)
        df_panel['carbon_emissions'] = (df_panel['generation'] * 1e8 * df_panel['emission_factor_g_kwh']) / 1e12
        
        counts = df_panel['plant_id_str'].value_counts()
        complete_ids = counts[counts == 10].index
        df_panel = df_panel[df_panel['plant_id_str'].isin(complete_ids)].copy()
        
        df_panel['plant_id'] = df_panel['plant_id_str'].astype('category').cat.codes
        df_panel = df_panel.sort_values(by=['plant_id_str', 'year']).reset_index(drop=True)

        PREDICTION_YEAR = config['analysis_params']['prediction_year']
        train_df = df_panel[df_panel['year'] < PREDICTION_YEAR].copy()
        test_df = df_panel[df_panel['year'] == PREDICTION_YEAR].copy()
        
        print("Data loading and preprocessing complete.")
        return train_df, test_df, df_panel
        
    except Exception as e:
        print(f"An error occurred during data processing: {e}")
        return None, None, None

def get_benchmark_data(df_panel):
    """Calculate benchmark carbon emissions.
    Uses provincial emission factors and generation data.
    Returns aggregated results by province."""
    # 按省份汇总发电量(单位：亿千瓦时)
    province_generation = df_panel.groupby('province')['generation'].sum() / 1e8
    
    # 转换为DataFrame
    df_benchmark = pd.DataFrame({
        'province': province_generation.index,
        'generation': province_generation.values
    })
    
    # 计算基准碳排放(单位：百万吨CO2)
    config = load_config()
    EMISSION_FACTORS = config['data_constants']['emission_factors_province']
    df_benchmark['benchmark_carbon_emissions'] = df_benchmark.apply(
        lambda row: row['generation'] * EMISSION_FACTORS.get(row['province'], 0),
        axis=1
    )
    
    return df_benchmark[['province', 'benchmark_carbon_emissions']]