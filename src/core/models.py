#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Define spatio-temporal LSTM and panel models for carbon emission prediction."""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import r2_score
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import RandomForestRegressor
import pickle
import os
import joblib

class SpatioTemporalLSTM(nn.Module):
    """Spatio-temporal LSTM model combining plant spatial features and time series patterns."""
    def __init__(self, num_plants, plant_emb_dim=64, dynamic_input_dim=1, static_input_dim=2, 
                 lstm_hidden_dim=512, lstm_layers=4, dropout=0.2):
        super(SpatioTemporalLSTM, self).__init__()
        self.plant_embedding = nn.Embedding(num_embeddings=num_plants, embedding_dim=plant_emb_dim)
        lstm_input_dim = dynamic_input_dim + static_input_dim + plant_emb_dim
        self.lstm = nn.LSTM(input_size=lstm_input_dim, hidden_size=lstm_hidden_dim, 
                           num_layers=lstm_layers, batch_first=True, 
                           dropout=dropout if lstm_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(lstm_hidden_dim, 1)

    def forward(self, x_dynamic, x_static, plant_ids):
        """Forward pass for the LSTM model."""
        plant_emb = self.plant_embedding(plant_ids)
        seq_len = x_dynamic.size(1)
        plant_emb_expanded = plant_emb.unsqueeze(1).repeat(1, seq_len, 1)
        x_static_expanded = x_static.unsqueeze(1).repeat(1, seq_len, 1)
        lstm_input = torch.cat([x_dynamic, x_static_expanded, plant_emb_expanded], dim=-1)
        lstm_out, _ = self.lstm(lstm_input)
        last_hidden_state = lstm_out[:, -1, :]
        last_hidden_state = self.dropout(last_hidden_state)
        prediction = self.output_layer(last_hidden_state)
        return prediction

def train_lstm_model(train_df, target_col, num_plants, epochs=200):
    """Train LSTM model for carbon emission prediction."""
    print(f"\n--- Training LSTM model, target: {target_col} ---")
    
    time_varying_features = ['light_intensity']
    static_features = ['lat', 'lon']
    sequence_length = train_df['year'].nunique()
    
    scalers_X = {col: MinMaxScaler() for col in time_varying_features + static_features}
    scaler_y = StandardScaler()

    train_df_scaled = train_df.copy()
    for col in scalers_X:
        train_df_scaled[col] = scalers_X[col].fit_transform(train_df[[col]])
    train_df_scaled[target_col] = scaler_y.fit_transform(train_df[[target_col]])

    X_dynamic_seq = np.stack([train_df_scaled.pivot(index='plant_id', columns='year', values=col).values 
                             for col in time_varying_features], axis=-1)
    X_static_seq = train_df.drop_duplicates(subset='plant_id').sort_values('plant_id')[static_features].values
    for i, col in enumerate(static_features):
        X_static_seq[:, i] = scalers_X[col].transform(X_static_seq[:, i].reshape(-1, 1)).flatten()
    y_seq = train_df.pivot(index='plant_id', columns='year', values=target_col).values
    plant_ids = train_df.drop_duplicates(subset='plant_id').sort_values('plant_id')['plant_id'].values

    X_dynamic_tensor = torch.tensor(X_dynamic_seq, dtype=torch.float)
    X_static_tensor = torch.tensor(X_static_seq, dtype=torch.float)
    y_tensor = torch.tensor(y_seq, dtype=torch.float)
    plant_ids_tensor = torch.tensor(plant_ids, dtype=torch.long)

    dataset = TensorDataset(X_dynamic_tensor, X_static_tensor, plant_ids_tensor, torch.tensor(y_seq, dtype=torch.float))
    loader = DataLoader(dataset, batch_size=128, shuffle=True)
    
    model = SpatioTemporalLSTM(
        num_plants=num_plants,
        plant_emb_dim=64,
        lstm_hidden_dim=128,
        lstm_layers=4,
        dropout=0.2
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=10)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for x_dyn_batch, x_stat_batch, id_batch, y_batch in loader:
            optimizer.zero_grad()
            y_pred_scaled = model(x_dyn_batch[:, :-1, :], x_stat_batch, id_batch)

            y_true_unscaled = y_batch[:, -1].unsqueeze(-1)
            mean_ = torch.tensor(scaler_y.mean_, dtype=torch.float, device=y_true_unscaled.device)
            scale_ = torch.tensor(scaler_y.scale_, dtype=torch.float, device=y_true_unscaled.device)
            y_true_scaled = (y_true_unscaled - mean_) / scale_
            loss = criterion(y_pred_scaled, y_true_scaled)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")
            scheduler.step(epoch_loss)
    
    print(f"LSTM model training completed, final loss: {epoch_loss:.4f}")
    
    from src.utils.helpers import get_models_dir, ensure_dir
    models_dir = get_models_dir()
    ensure_dir(models_dir)
    
    torch.save(model.state_dict(), os.path.join(models_dir, 'lstm_model.pth'))
    model_params = {
        'num_plants': num_plants,
        'plant_emb_dim': 64,
        'lstm_hidden_dim': 128,
        'lstm_layers': 4,
        'dropout': 0.2
    }
    with open(os.path.join(models_dir, 'lstm_params.pkl'), 'wb') as f:
        pickle.dump(model_params, f)
    
    with open(os.path.join(models_dir, 'scalers_X.pkl'), 'wb') as f:
        pickle.dump(scalers_X, f)
    with open(os.path.join(models_dir, 'scaler_y.pkl'), 'wb') as f:
        pickle.dump(scaler_y, f)
    
    print(f"LSTM model saved to: {models_dir}")
    return model, scalers_X, scaler_y

def load_lstm_model():
    """Load saved LSTM model and scalers."""
    try:
        from src.utils.helpers import get_models_dir
        models_dir = get_models_dir()
        
        model_path = os.path.join(models_dir, 'lstm_model.pth')
        params_path = os.path.join(models_dir, 'lstm_params.pkl')
        scalers_x_path = os.path.join(models_dir, 'scalers_X.pkl')
        scaler_y_path = os.path.join(models_dir, 'scaler_y.pkl')
        
        if not all(os.path.exists(path) for path in [model_path, params_path, scalers_x_path, scaler_y_path]):
            print("Model files incomplete, need to retrain")
            return None, None, None, False
        
        with open(params_path, 'rb') as f:
            model_params = pickle.load(f)
        
        # 创建模型实例
        model = SpatioTemporalLSTM(**model_params)
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        # 加载缩放器
        with open(scalers_x_path, 'rb') as f:
            scalers_X = pickle.load(f)
        with open(scaler_y_path, 'rb') as f:
            scaler_y = pickle.load(f)
        
        print(f"LSTM model loaded from {models_dir}")
        return model, scalers_X, scaler_y, True
        
    except Exception as e:
        print(f"Failed to load LSTM model: {e}")
        return None, None, None, False

def compare_models(test_df_with_pred, target_col):
    """
    比较各模型的性能
    
    参数:
        test_df_with_pred: 包含各模型预测结果的测试数据
        target_col: 目标列名
        
    返回:
        dict: 各模型的性能指标
    """
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    
    metrics = {}
    
    # 计算LSTM模型的性能
    if 'predicted_lstm' in test_df_with_pred.columns:
        metrics['lstm'] = {
            'r2': r2_score(test_df_with_pred[target_col], test_df_with_pred['predicted_lstm']),
            'mae': mean_absolute_error(test_df_with_pred[target_col], test_df_with_pred['predicted_lstm']),
            'rmse': np.sqrt(mean_squared_error(test_df_with_pred[target_col], test_df_with_pred['predicted_lstm'])),
            'mape': np.mean(np.abs((test_df_with_pred[target_col] - test_df_with_pred['predicted_lstm']) 
                                  / test_df_with_pred[target_col])) * 100
        }
    
    # 计算ARIMA模型的性能
    if 'predicted_arima' in test_df_with_pred.columns:
        metrics['arima'] = {
            'r2': r2_score(test_df_with_pred[target_col], test_df_with_pred['predicted_arima']),
            'mae': mean_absolute_error(test_df_with_pred[target_col], test_df_with_pred['predicted_arima']),
            'rmse': np.sqrt(mean_squared_error(test_df_with_pred[target_col], test_df_with_pred['predicted_arima'])),
            'mape': np.mean(np.abs((test_df_with_pred[target_col] - test_df_with_pred['predicted_arima']) 
                                  / test_df_with_pred[target_col])) * 100
        }
    
    # 计算XGBoost模型的性能
    if 'predicted_xgboost' in test_df_with_pred.columns:
        metrics['xgboost'] = {
            'r2': r2_score(test_df_with_pred[target_col], test_df_with_pred['predicted_xgboost']),
            'mae': mean_absolute_error(test_df_with_pred[target_col], test_df_with_pred['predicted_xgboost']),
            'rmse': np.sqrt(mean_squared_error(test_df_with_pred[target_col], test_df_with_pred['predicted_xgboost'])),
            'mape': np.mean(np.abs((test_df_with_pred[target_col] - test_df_with_pred['predicted_xgboost']) 
                                  / test_df_with_pred[target_col])) * 100
        }
    
    return metrics

def predict_with_lstm(model, test_df, scalers_X, scaler_y, train_df, target_col):
    """
    使用训练好的LSTM模型进行预测
    
    参数:
        model: 训练好的LSTM模型
        test_df: 测试数据
        scalers_X: 特征缩放器
        scaler_y: 目标缩放器
        train_df: 训练数据（用于获取历史序列）
        target_col: 目标列名
        
    返回:
        test_df_with_pred: 包含预测结果的测试数据
    """
    model.eval()
    
    # 特征与目标
    time_varying_features = ['light_intensity']  # 动态特征
    static_features = ['lat', 'lon']
    
    # 为每个测试样本准备历史序列数据
    test_plants = test_df['plant_id'].unique()
    predictions = []
    
    # 确保列名统一
    for plant_id in test_plants:
        # 获取该电厂的历史数据
        plant_history = train_df[train_df['plant_id'] == plant_id].sort_values('year')
        
        if len(plant_history) == 0:
            # 如果没有历史数据，跳过该电厂
            continue
            
        # 准备动态特征序列
        x_dynamic = np.zeros((1, len(plant_history), len(time_varying_features)))
        for i, feature in enumerate(time_varying_features):
            feature_seq = plant_history[feature].values
            x_dynamic[0, :, i] = scalers_X[feature].transform(feature_seq.reshape(-1, 1)).flatten()
            
        # 准备静态特征
        x_static = np.zeros((1, len(static_features)))
        for i, feature in enumerate(static_features):
            feature_val = plant_history[feature].iloc[0]
            x_static[0, i] = scalers_X[feature].transform([[feature_val]])[0, 0]
            
        # 转换为Tensor
        x_dynamic_tensor = torch.tensor(x_dynamic, dtype=torch.float)
        x_static_tensor = torch.tensor(x_static, dtype=torch.float)
        plant_id_tensor = torch.tensor([plant_id], dtype=torch.long)
        
        # 预测
        with torch.no_grad():
            y_pred_scaled = model(x_dynamic_tensor, x_static_tensor, plant_id_tensor)
            
        # 反向缩放
        y_pred = scaler_y.inverse_transform(y_pred_scaled.numpy())[0, 0]
        
        # 保存预测结果
        test_plant_row = test_df[test_df['plant_id'] == plant_id]
        predictions.append({
            'plant_id': plant_id,
            'plant_id_str': test_plant_row['plant_id_str'].iloc[0],
            'province': test_plant_row['province'].iloc[0],
            'actual': test_plant_row[target_col].iloc[0],
            'predicted_lstm': y_pred
        })
    
    test_df_with_pred = test_df.copy()
    for pred in predictions:
        test_df_with_pred.loc[test_df_with_pred['plant_id'] == pred['plant_id'], 'predicted_lstm'] = pred['predicted_lstm']
    
    return test_df_with_pred

def train_arima_model(train_df, target_col):
    """
    训练ARIMA模型
    
    参数:
        train_df: 训练数据
        target_col: 目标列名
        
    返回:
        model: 训练好的ARIMA模型
    """
    print(f"\n--- Training ARIMA model, target: {target_col} ---")
    
    # 按时间排序
    train_df = train_df.sort_values('year')
    
    # 训练ARIMA模型
    model = ARIMA(train_df[target_col], order=(1, 1, 1))
    model_fit = model.fit()
    
    print(f"ARIMA model training completed")
    
    # 保存模型
    from src.utils.helpers import get_models_dir, ensure_dir
    models_dir = get_models_dir()
    ensure_dir(models_dir)
    
    with open(os.path.join(models_dir, 'arima_model.pkl'), 'wb') as f:
        pickle.dump(model_fit, f)
    
    print(f"ARIMA model saved to: {models_dir}")
    return model_fit

def load_arima_model():
    """
    加载已保存的ARIMA模型
    
    返回:
        model: 加载的模型
        success: 是否成功加载
    """
    try:
        from src.utils.helpers import get_models_dir
        models_dir = get_models_dir()
        model_path = os.path.join(models_dir, 'arima_model.pkl')
        
        if not os.path.exists(model_path):
            print("ARIMA model file does not exist, need to retrain")
            return None, False
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        print(f"ARIMA model loaded from {models_dir}")
        return model, True
        
    except Exception as e:
        print(f"Failed to load ARIMA model: {e}")
        return None, False

def load_random_forest_model():
    """
    加载已保存的随机森林模型
    
    返回:
        model: 加载的模型
        success: 是否成功加载
    """
    try:
        from src.utils.helpers import get_models_dir
        models_dir = get_models_dir()
        model_path = os.path.join(models_dir, 'random_forest_model.pkl')
        
        if not os.path.exists(model_path):
            print("Random Forest model file does not exist, need to retrain")
            return None, False
        
        model = joblib.load(model_path)
        
        print(f"Random Forest model loaded from {models_dir}")
        return model, True
        
    except Exception as e:
        print(f"Failed to load Random Forest model: {e}")
        return None, False

def predict_with_arima(model, test_df, target_col):
    """
    使用训练好的ARIMA模型进行预测
    
    参数:
        model: 训练好的ARIMA模型
        test_df: 测试数据
        target_col: 目标列名
        
    返回:
        test_df_with_pred: 包含预测结果的测试数据
    """
    # 预测
    predictions = model.forecast(steps=len(test_df))
    
    # 保存预测结果
    test_df_with_pred = test_df.copy()
    test_df_with_pred['predicted_arima'] = predictions.values
    
    return test_df_with_pred

def train_random_forest_model(train_df, target_col):
    """
    训练RandomForest模型
    
    参数:
        train_df: 训练数据
        target_col: 目标列名
        
    返回:
        model: 训练好的RandomForest模型
    """
    print(f"\n--- Training RandomForest model, target: {target_col} ---")
    
    # 特征和目标
    features = ['light_intensity', 'lat', 'lon']
    X = train_df[features]
    y = train_df[target_col]
    
    # 训练RandomForest模型
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    print(f"RandomForest model training completed")
    
    # 保存模型
    from src.utils.helpers import get_models_dir, ensure_dir
    models_dir = get_models_dir()
    ensure_dir(models_dir)
    
    joblib.dump(model, os.path.join(models_dir, 'random_forest_model.pkl'))
    
    print(f"RandomForest model saved to: {models_dir}")
    return model

def predict_with_random_forest(model, test_df, target_col):
    """
    使用训练好的RandomForest模型进行预测
    
    参数:
        model: 训练好的RandomForest模型
        test_df: 测试数据
        target_col: 目标列名
        
    返回:
        test_df_with_pred: 包含预测结果的测试数据
    """
    # 特征
    features = ['light_intensity', 'lat', 'lon']
    X_test = test_df[features]
    
    # 预测
    predictions = model.predict(X_test)
    
    # 保存预测结果
    test_df_with_pred = test_df.copy()
    test_df_with_pred['predicted_random_forest'] = predictions
    
    return test_df_with_pred

def train_panel_fixed_effects_model(train_df, target_col='carbon_emissions', feature_col='light_intensity'):
    """
    训练面板固定效应模型
    
    参数:
        train_df: 训练数据
        target_col: 目标列名
        feature_col: 特征列名
        
    返回:
        model: 训练好的模型
    """
    print(f"\n--- 正在训练面板固定效应模型，目标: {target_col} ---")
    
    # 准备面板数据
    train_df_panel = train_df.set_index(['plant_id', 'year'])
    
    # 构建模型公式
    formula = f"{target_col} ~ {feature_col} + EntityEffects + TimeEffects"
    
    # 训练模型
    model = PanelOLS.from_formula(formula, data=train_df_panel)
    results = model.fit()
    
    print(f"面板固定效应模型训练完成，R²: {results.rsquared:.4f}")
    
    # 保存模型
    from src.utils.helpers import get_models_dir, ensure_dir
    models_dir = get_models_dir()
    ensure_dir(models_dir)
    
    with open(os.path.join(models_dir, 'panel_model.pkl'), 'wb') as f:
        pickle.dump(results, f)
    
    print(f"面板固定效应模型已保存到: {models_dir}")
    return results

def load_panel_model():
    """
    加载已保存的面板固定效应模型
    
    返回:
        model: 加载的模型
        success: 是否成功加载
    """
    try:
        from src.utils.helpers import get_models_dir
        models_dir = get_models_dir()
        model_path = os.path.join(models_dir, 'panel_model.pkl')
        
        if not os.path.exists(model_path):
            print("面板模型文件不存在，需要重新训练")
            return None, False
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        print(f"面板固定效应模型已从 {models_dir} 加载")
        return model, True
        
    except Exception as e:
        print(f"加载面板模型失败: {e}")
        return None, False

def predict_with_panel_model(model_results, test_df, train_df, target_col='carbon_emissions', feature_col='light_intensity'):
    """
    使用面板固定效应模型进行预测
    
    参数:
        model_results: 训练好的面板模型结果
        test_df: 测试数据
        train_df: 训练数据（用于获取固定效应）
        target_col: 目标列名
        feature_col: 特征列名
        
    返回:
        test_df_with_pred: 包含预测结果的测试数据
    """
    # 获取模型系数
    coef = model_results.params[feature_col]
    
    # 计算每个电厂的固定效应
    plant_effects = {}
    for plant_id in train_df['plant_id'].unique():
        plant_data = train_df[train_df['plant_id'] == plant_id]
        plant_effects[plant_id] = (plant_data[target_col] - coef * plant_data[feature_col]).mean()
    
    # 进行预测
    test_df_with_pred = test_df.copy()
    test_df_with_pred[f'{target_col}_pred_panel'] = test_df_with_pred.apply(
        lambda row: plant_effects.get(row['plant_id'], 0) + coef * row[feature_col], 
        axis=1
    )
    
    return test_df_with_pred