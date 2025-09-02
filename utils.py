import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def smape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred)
    ratio = np.where(denominator == 0, 0, 2 * np.abs(y_pred - y_true) / denominator)
    return np.mean(ratio) * 100

def load_and_clean_data(generation_file, light_file):
    try:
        # Load data
        df_generation_wide = pd.read_csv(generation_file, index_col=0, encoding='gbk')
        df_light_wide = pd.read_csv(light_file, index_col=0, encoding='gbk')
        
        # Process generation data
        id_vars_gen = ['纬度', '经度', '省份']
        value_vars_gen = [f'{year}年实际发电量' for year in range(2013, 2023)]
        df_generation_long = df_generation_wide.reset_index().rename(columns={'index': 'plant_id_str'})
        df_generation_long = df_generation_long.melt(id_vars=id_vars_gen + ['plant_id_str'], 
                                                   value_vars=value_vars_gen, 
                                                   var_name='year_str', 
                                                   value_name='generation')
        df_generation_long['year'] = df_generation_long['year_str'].str.extract(r'(\d{4})').astype(int)
        
        # Process light intensity data
        correct_light_cols_map = {f'light{year}': f'light_{year}' for year in range(2013, 2023)}
        df_light_wide.rename(columns=correct_light_cols_map, inplace=True)
        value_vars_light = [f'light_{year}' for year in range(2013, 2023)]
        df_light_long = df_light_wide.reset_index().rename(columns={'index': 'plant_id_str'})
        df_light_long = df_light_long[['plant_id_str'] + value_vars_light].melt(id_vars=['plant_id_str'], 
                                                                              value_vars=value_vars_light, 
                                                                              var_name='year_str', 
                                                                              value_name='light_intensity')
        df_light_long['year'] = df_light_long['year_str'].str.extract(r'(\d{4})').astype(int)
        
        # Merge data
        df_panel = pd.merge(df_generation_long[['plant_id_str', 'year', '纬度', '经度', '省份', 'generation']], 
                           df_light_long[['plant_id_str', 'year', 'light_intensity']], 
                           on=['plant_id_str', 'year'])
        df_panel.rename(columns={'纬度': 'lat', '经度': 'lon', '省份': 'province'}, inplace=True)
        df_panel.dropna(inplace=True)
        
        # Filter complete data
        counts = df_panel['plant_id_str'].value_counts()
        complete_ids = counts[counts == 10].index
        df_panel = df_panel[df_panel['plant_id_str'].isin(complete_ids)].copy()
        df_panel = df_panel.sort_values(by=['plant_id_str', 'year']).reset_index(drop=True)
        
        # Split into train and test sets
        train_df = df_panel[df_panel['year'] < 2022].copy()
        test_df = df_panel[df_panel['year'] == 2022].copy()
        
        return train_df, test_df
    except Exception as e:
        print(f"Error during data processing: {e}")
        raise

def clean_province_name(province):
    suffixes = ['省', '市', '自治区', '维吾尔', '壮族', '回族', '特别行政区']
    if isinstance(province, str):
        for suffix in suffixes:
            province = province.replace(suffix, '')
    return province

def evaluate_model(y_true, y_pred):
    # Evaluate model performance using multiple metrics
    return {
        'R2': r2_score(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
        'sMAPE': smape(y_true, y_pred)
    }