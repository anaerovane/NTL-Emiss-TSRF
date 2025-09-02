import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import warnings
from linearmodels.panel import PanelOLS
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Import custom modules
from config import data_paths, model_params, train_params
from utils import evaluate_model
from models import SimpleSpatioTemporalTransformer, create_transformer_dataloader
from data_processing import data_processor

# Ignore benign warnings
warnings.filterwarnings('ignore', category=FutureWarning)
print("Libraries imported successfully, starting script execution...")

def load_and_prepare_data():
    print("Loading and preparing data...")
    train_df, test_df = data_processor.load_data()
    print(f"Data loading completed, training set size: {len(train_df)}, test set size: {len(test_df)}")
    return train_df, test_df

def fit_benchmark_models(train_df, test_df):
    print("\n--- Fitting benchmark models ---")
    results_summary = {}
    
    # Prepare indexed data for TWFE
    train_df_indexed = train_df.set_index(['plant_id_str', 'year'])
    
    # Model A: Pooled OLS
    print("Fitting Pooled OLS model...")
    exog_ols_train = sm.add_constant(train_df[['light_intensity']])
    exog_ols_test = sm.add_constant(test_df[['light_intensity']])
    ols_model = sm.OLS(train_df['generation'], exog_ols_train).fit()
    ols_preds = ols_model.predict(exog_ols_test)
    results_summary['Pooled OLS'] = evaluate_model(test_df['generation'], ols_preds)
    
    # Model B: Two-Way Fixed Effects (TWFE)
    print("Fitting Two-Way Fixed Effects model...")
    exog_twfe = sm.add_constant(train_df_indexed[['light_intensity']])
    twfe_model = PanelOLS(train_df_indexed['generation'], exog_twfe, entity_effects=True, time_effects=True).fit()
    
    # Get entity effects and time effect for 2022
    entity_effects = twfe_model.estimated_effects.unstack(level='year').mean(axis=1)
    time_effect_2022 = twfe_model.estimated_effects.unstack(level='plant_id_str').mean(axis=1).iloc[-1]
    
    # Predict
    test_df_merged = test_df.merge(entity_effects.rename('entity_effect'), left_on='plant_id_str', right_index=True)
    twfe_preds = twfe_model.params['const'] + twfe_model.params['light_intensity'] * test_df_merged['light_intensity'] + test_df_merged['entity_effect'] + time_effect_2022
    results_summary['TWFE'] = evaluate_model(test_df_merged['generation'], twfe_preds)
    
    # Add TWFE residuals to training data
    train_df = train_df.merge(twfe_model.resids.rename('twfe_residuals').reset_index(), on=['plant_id_str', 'year'])
    
    # Model C: Gradient Boosting
    print("Fitting Gradient Boosting model...")
    X_train_gb, y_train_gb, X_test_gb = data_processor.get_xy_for_gb()
    gb_model = GradientBoostingRegressor(**model_params['gradient_boosting'])
    gb_model.fit(X_train_gb, y_train_gb)
    gb_preds = gb_model.predict(X_test_gb)
    results_summary['Gradient Boosting'] = evaluate_model(test_df['generation'], gb_preds)
    
    print("Benchmark models fitting completed.")
    return results_summary, train_df, test_df_merged, ols_preds, twfe_preds, gb_preds

def train_tsrf_model(train_df):
    print("\n--- Building and training key model: TSRF - Spatio-Temporal Transformer ---")
    
    # Prepare data
    feature_cols = ['light_intensity', 'lat', 'lon']
    target_col = 'twfe_residuals'
    
    # Initialize scalers
    scalers_X = {col: MinMaxScaler() for col in feature_cols}
    scaler_y = StandardScaler()
    
    # Create dataloader
    dataloader, X_transformer = create_transformer_dataloader(
        train_df, feature_cols, target_col, 
        train_params['batch_size'], 
        scalers_X, scaler_y
    )
    
    print("Transformer dataloader prepared.")
    
    # Initialize model
    model_tsrf = SimpleSpatioTemporalTransformer(**model_params['spatio_temporal_transformer'])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model_tsrf.parameters(), 
        lr=train_params['learning_rate'], 
        weight_decay=train_params['weight_decay']
    )
    
    # Train model
    epochs = train_params['epochs']
    print(f"Starting TSRF-Transformer model training for {epochs} epochs...")
    for epoch in range(epochs):
        for xt_batch, yt_batch in dataloader:
            optimizer.zero_grad()
            output = model_tsrf(xt_batch)
            loss = criterion(output, yt_batch)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
    
    # Predict residuals on training set
    model_tsrf.eval()
    with torch.no_grad():
        residual_preds_scaled = model_tsrf(X_transformer)
    residual_preds = scaler_y.inverse_transform(residual_preds_scaled.numpy()).flatten()
    
    return model_tsrf, residual_preds, scalers_X, scaler_y, X_transformer

def save_results(results_summary, test_df_merged, ols_preds, twfe_preds, gb_preds, final_preds, train_df, model_tsrf, scalers_X, scaler_y, X_transformer):
    print("\nSaving your work results...")
    
    # 1. Save performance evaluation results
    df_results = pd.DataFrame(results_summary).T.reset_index().rename(columns={'index': 'Model'})
    df_results.to_csv('df_results.csv', index=False, encoding='utf-8-sig')
    print("  - Successfully saved `df_results.csv`")
    
    # 2. Save DataFrame with all predictions
    df_final_predictions = test_df_merged.copy()
    df_final_predictions['pred_ols'] = ols_preds.values
    df_final_predictions['pred_twfe'] = twfe_preds.values
    df_final_predictions['pred_gb'] = gb_preds
    df_final_predictions['pred_tsrf'] = final_preds
    df_final_predictions.to_csv('df_final_predictions.csv', index=False, encoding='utf-8-sig')
    print("  - Successfully saved `df_final_predictions.csv`")
    
    # 3. Save training data
    train_df.to_csv('train_df_for_viz.csv', index=False, encoding='utf-8-sig')
    print("  - Successfully saved `train_df_for_viz.csv`")
    
    # 4. Save trained TSRF-Transformer model
    torch.save(model_tsrf.state_dict(), 'tsrf_model_statedict.pth')
    print("  - Successfully saved `tsrf_model_statedict.pth`")
    
    # 5. Save scalers for data inverse transformation
    with open('scalers.pkl', 'wb') as f:
        pickle.dump({'scalers_X': scalers_X, 'scaler_y': scaler_y}, f)
    print("  - Successfully saved `scalers.pkl`")
    
    # 6. Save Transformer input data
    torch.save(X_transformer, 'X_transformer_tensor.pt')
    print("  - Successfully saved `X_transformer_tensor.pt`")
    
    print("\nAll results saved successfully!")

def main():
    # Load and prepare data
    train_df, test_df = load_and_prepare_data()
    
    # Fit benchmark models
    results_summary, train_df, test_df_merged, ols_preds, twfe_preds, gb_preds = fit_benchmark_models(train_df, test_df)
    
    # Train TSRF model
    model_tsrf, residual_preds, scalers_X, scaler_y, X_transformer = train_tsrf_model(train_df)
    
    # Calculate final predictions
    final_preds = twfe_preds.values + residual_preds
    results_summary['TSRF-Transformer'] = evaluate_model(test_df_merged['generation'], final_preds)
    
    # Save results
    save_results(results_summary, test_df_merged, ols_preds, twfe_preds, gb_preds, final_preds, train_df, model_tsrf, scalers_X, scaler_y, X_transformer)
    
    print("\n--- Model Performance Comparison ---")
    df_results = pd.DataFrame(results_summary).T
    print(df_results.round(4))

if __name__ == "__main__":
    main()