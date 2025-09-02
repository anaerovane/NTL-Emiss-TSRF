# Configuration parameters and constants

# Data file paths
data_paths = {
    'generation_data': 'thermal_power_generation_data.csv',
    'light_intensity_data': 'thermal_power_light_intensity_data.csv'
}

# Model parameters
model_params = {
    'spatio_temporal_transformer': {
        'input_dim': 3,
        'd_model': 64,
        'nhead': 4,
        'num_encoder_layers': 3,
        'dim_feedforward': 256,
        'dropout': 0.1
    },
    'gradient_boosting': {
        'n_estimators': 100,
        'learning_rate': 0.1,
        'max_depth': 5,
        'random_state': 42
    }
}

train_params = {
    'epochs': 400,
    'batch_size': 256,
    'learning_rate': 0.001,
    'weight_decay': 1e-5
}

COLORS_RGB = {
    'primary_purple': (117/255, 117/255, 235/255),
    'accent_red': (157/255, 29/255, 29/255),
    'accent_pink': (216/255, 156/255, 205/255),
    'accent_orange': (242/255, 169/255, 48/255),
    'accent_green': (140/255, 178/255, 102/255),
    'deep_indigo': (43/255, 48/255, 122/255),
    'sky_blue': (119/255, 194/255, 243/255),
    'soft_pink': (216/255, 160/255, 199/255),
    'muted_purple': (169/255, 111/255, 176/255)
}

# Carbon emission factor (unit: tons CO2/100 million kWh)
EMISSION_FACTOR = 81675