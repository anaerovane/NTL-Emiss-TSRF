import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from config import data_paths
from utils import load_and_clean_data

class DataProcessor:
    def __init__(self):
        self.train_df = None
        self.test_df = None
        self.scalers_X = None
        self.scaler_y = None
    
    def load_data(self):
        # Load and clean data
        self.train_df, self.test_df = load_and_clean_data(
            data_paths['generation_data'],
            data_paths['light_intensity_data']
        )
        return self.train_df, self.test_df
    
    def prepare_for_transformer(self, feature_cols=['light_intensity', 'lat', 'lon'], target_col='twfe_residuals'):
        if self.train_df is None:
            self.load_data()
        
        # Initialize scalers
        self.scalers_X = {col: MinMaxScaler() for col in feature_cols}
        self.scaler_y = StandardScaler()
        
        # Scale data
        train_df_scaled = self.train_df.copy()
        for col in feature_cols:
            train_df_scaled[col] = self.scalers_X[col].fit_transform(self.train_df[[col]])
        train_df_scaled[target_col] = self.scaler_y.fit_transform(self.train_df[[target_col]])
        
        return train_df_scaled, self.scalers_X, self.scaler_y
    
    def get_panel_data_for_twfe(self):
        if self.train_df is None:
            self.load_data()
        
        # Prepare indexed data for TWFE model
        train_df_indexed = self.train_df.set_index(['plant_id_str', 'year'])
        return train_df_indexed
    
    def get_xy_for_gb(self, feature_cols=['light_intensity', 'lat', 'lon', 'year'], target_col='generation'):
        if self.train_df is None:
            self.load_data()
        
        X_train = self.train_df[feature_cols]
        y_train = self.train_df[target_col]
        X_test = self.test_df[feature_cols]
        
        return X_train, y_train, X_test

# Singleton instance for global access
data_processor = DataProcessor()