import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

class SpatioTemporalTransformer(nn.Module):
    def __init__(self, input_dim=3, d_model=64, nhead=4, num_encoder_layers=3, dim_feedforward=256, dropout=0.1):
        super(SpatioTemporalTransformer, self).__init__()
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, 9, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers)
        self.output_layer = nn.Linear(d_model, 1)
        self.attention_weights = None
        self._register_attention_hook(self.transformer_encoder.layers[-1])
    
    def _register_attention_hook(self, layer):
        def hook(module, input, output):
            self.attention_weights = module.self_attn(input[0], input[0], input[0])[1]
        layer.register_forward_hook(hook)
    
    def forward(self, src):
        src = self.input_embedding(src) + self.pos_encoder
        encoded_output = self.transformer_encoder(src)
        final_output = self.output_layer(encoded_output[:, -1, :])
        return final_output

# Simplified version of the transformer for training
class SimpleSpatioTemporalTransformer(nn.Module):
    def __init__(self, input_dim=3, d_model=64, nhead=4, num_encoder_layers=3, dim_feedforward=256, dropout=0.1):
        super(SimpleSpatioTemporalTransformer, self).__init__()
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, 9, d_model))
        self.encoder_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
            for _ in range(num_encoder_layers)
        ])
        self.output_layer = nn.Linear(d_model, 1)
        self.attention_weights = None
    
    def forward(self, src):
        src = self.input_embedding(src) + self.pos_encoder
        output = src
        for i, layer in enumerate(self.encoder_layers):
            if i == len(self.encoder_layers) - 1:
                # Simplified attention mechanism capture
                output, self.attention_weights = layer.self_attn(output, output, output)
                output = layer.norm1(output + layer.dropout1(output))
                output = layer.norm2(output + layer.dropout2(layer.linear2(layer.activation(layer.linear1(output)))))
            else:
                output = layer(output)
        final_output = self.output_layer(output[:, -1, :])
        return final_output

def create_transformer_dataloader(train_df, feature_cols, target_col, batch_size, scalers_X, scaler_y):
    # Scale data
    train_df_scaled = train_df.copy()
    for col in feature_cols:
        train_df_scaled[col] = scalers_X[col].fit_transform(train_df[[col]])
    train_df_scaled[target_col] = scaler_y.fit_transform(train_df[[target_col]])
    
    # Convert to sequence format
    feature_sequences = np.stack([
        train_df_scaled.pivot(index='plant_id_str', columns='year', values=col).values 
        for col in feature_cols
    ], axis=-1)
    residual_sequences = train_df_scaled.pivot(index='plant_id_str', columns='year', values=target_col).values
    
    # Convert to Tensor
    X_transformer = torch.from_numpy(feature_sequences).float()
    y_transformer = torch.from_numpy(residual_sequences[:, -1]).float().unsqueeze(-1)
    
    # Create dataset and dataloader
    dataset = TensorDataset(X_transformer, y_transformer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    return dataloader, X_transformer