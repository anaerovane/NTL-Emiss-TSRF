import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import geopandas as gpd
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import PartialDependenceDisplay
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings
from config import COLORS_RGB
from utils import clean_province_name

# Import custom modules
warnings.filterwarnings('ignore', category=FutureWarning)

class Visualizer:
    def __init__(self):
        # Set visualization theme and color configuration
        self._set_theme()
        self.colors = COLORS_RGB
        self.palette = [self.colors['deep_indigo'], self.colors['sky_blue'], self.colors['muted_purple'], self.colors['soft_pink']]
        self._create_cmaps()
    
    def _set_theme(self):
        sns.set_style("whitegrid", {'axes.edgecolor': '#333333', 'grid.color': '#f5f5f5'})
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
    
    def _create_cmaps(self):
        self.cmap_sequential_indigo = mcolors.LinearSegmentedColormap.from_list(
            "cmap_sequential_indigo", ["#FFFFFF", self.colors['deep_indigo']]
        )
        self.cmap_diverging_error = mcolors.LinearSegmentedColormap.from_list(
            "cmap_diverging_error", [self.colors['sky_blue'], "#FFFFFF", self.colors['muted_purple']]
        )
    
    def load_data(self):
        try:
            df_results = pd.read_csv('df_results.csv')
            df_final_predictions = pd.read_csv('df_final_predictions.csv')
            train_df = pd.read_csv('train_df_for_viz.csv')
            X_transformer = torch.load('X_transformer_tensor.pt')
            
            df_final_predictions['plant_id_str'] = df_final_predictions['plant_id_str'].astype(str)
            train_df['plant_id_str'] = train_df['plant_id_str'].astype(str)
            
            if 'province' in df_final_predictions.columns:
                df_final_predictions['province_clean'] = df_final_predictions['province'].apply(clean_province_name)
                print("Successfully loaded all files and created 'province_clean' column.")
            else:
                raise KeyError("'province' column not found in df_final_predictions.csv")
            
            return df_results, df_final_predictions, train_df, X_transformer
        except Exception as e:
            print(f"[Error] Failed to load data files: {e}.")
            raise
    
    def generate_summary_tables(self, df_results, df_final_predictions):
        print("\n--- Generating summary tables ---")
        
        df_results_styled = df_results.set_index('Model').round(3)
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.axis('off')
        ax.set_title('Overall Model Performance Metrics (Test Set: 2022)', fontsize=16, weight='bold')
        table = ax.table(cellText=df_results_styled.values, colLabels=df_results_styled.columns,
                         rowLabels=df_results_styled.index, loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1.2, 1.8)
        plt.savefig('table_01_performance_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Generated table: table_01_performance_summary.png")
        
        df_final_predictions['abs_error'] = (df_final_predictions['pred_tsrf'] - df_final_predictions['generation']).abs()
        df_pred_examples = pd.concat([
            df_final_predictions.nlargest(5, 'abs_error'),
            df_final_predictions.nsmallest(5, 'abs_error')
        ]).reset_index(drop=True)
        df_pred_examples['Prediction Type'] = ['Worst 5']*5 + ['Best 5']*5
        df_pred_examples_styled = df_pred_examples[['Prediction Type', 'plant_id_str', 'generation', 'pred_tsrf', 'abs_error']].round(2)
        
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.axis('off')
        ax.set_title('TSRF Model: Best and Worst Prediction Examples', fontsize=16, weight='bold')
        table = ax.table(cellText=df_pred_examples_styled.values,
                         colLabels=['Type', 'Plant ID', 'Actual', 'Predicted', 'Abs. Error'],
                         loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1.2, 2.0)
        plt.savefig('table_02_prediction_examples.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Generated table: table_02_prediction_examples.png")
    
    def generate_comparative_plots(self, df_results, df_final_predictions):
        print("\n--- Generating comparative and diagnostic plots ---")
        
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        fig.suptitle('Overall Model Performance Comparison (Test Set: 2022)', fontsize=22, weight='bold')
        sns.barplot(x='Model', y='R2', data=df_results.sort_values('R2', ascending=False), ax=axes[0], palette=self.palette)
        axes[0].set_title('Model R-squared (R²)', fontsize=16); axes[0].set_xlabel(''); axes[0].set_ylabel('R² Score')
        sns.barplot(x='Model', y='RMSE', data=df_results.sort_values('RMSE', ascending=True), ax=axes[1], palette=self.palette)
        axes[1].set_title('Root Mean Squared Error (RMSE)', fontsize=16); axes[1].set_xlabel(''); axes[1].set_ylabel('RMSE')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig('visualization_01_performance.png', dpi=300)
        plt.close()
        print("Generated plot: visualization_01_performance.png")
        
        r2_tsrf = df_results[df_results['Model'] == 'TSRF-Transformer']['R2'].iloc[0]
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(df_final_predictions['generation'], df_final_predictions['pred_tsrf'], alpha=0.4, color=self.colors['deep_indigo'], s=30)
        max_val = df_final_predictions['generation'].max()
        ax.plot([0, max_val], [0, max_val], ls='--', color=self.colors['muted_purple'], label='Perfect Fit Line')
        ax.set_title('TSRF Model: Actual vs. Predicted Generation', fontsize=18); ax.set_xlabel('Actual Generation'); ax.set_ylabel('Predicted Generation')
        ax.text(0.05, 0.95, f'$R^2 = {r2_tsrf:.3f}$', transform=ax.transAxes, fontsize=14, va='top', bbox=dict(boxstyle='round', facecolor=self.colors['soft_pink'], alpha=0.8))
        ax.legend(); ax.grid(True); plt.tight_layout()
        plt.savefig('visualization_02_actual_vs_pred.png', dpi=300)
        plt.close()
        print("Generated plot: visualization_02_actual_vs_pred.png")
        
        df_final_predictions['error_tsrf'] = df_final_predictions['pred_tsrf'] - df_final_predictions['generation']
        df_final_predictions['error_gb'] = df_final_predictions['pred_gb'] - df_final_predictions['generation']
        df_final_predictions['error_twfe'] = df_final_predictions['pred_twfe'] - df_final_predictions['generation']
        df_final_predictions['error_ols'] = df_final_predictions['pred_ols'] - df_final_predictions['generation']
        error_df = df_final_predictions.melt(id_vars='plant_id_str', 
                                            value_vars=['error_tsrf', 'error_gb', 'error_twfe', 'error_ols'], 
                                            var_name='Model', value_name='Error')
        
        fig, ax = plt.subplots(figsize=(12, 7))
        sns.kdeplot(data=error_df, x='Error', hue='Model', palette=self.palette, fill=True, alpha=0.1, linewidth=2.5)
        ax.axvline(0, color='black', linestyle='--')
        ax.set_title('Distribution of Prediction Errors by Model', fontsize=18)
        ax.set_xlabel('Prediction Error (Predicted - Actual)'); ax.set_ylabel('Density')
        plt.legend(title='Model', labels=['TSRF-Transformer', 'Gradient Boosting', 'TWFE', 'Pooled OLS'])
        plt.tight_layout()
        plt.savefig('visualization_03_error_distribution.png', dpi=300)
        plt.close()
        print("Generated plot: visualization_03_error_distribution.png")
    
    def generate_advanced_analysis(self, train_df, df_final_predictions, model_tsrf):
        print("\n--- Generating advanced analysis ---")
        
        try:
            sample_plant_id = train_df['plant_id_str'].iloc[0]
            plant_df = train_df[train_df['plant_id_str'] == sample_plant_id].copy()
            plant_df['date'] = pd.to_datetime(plant_df['year'], format='%Y')
            plant_history = plant_df.set_index('date')['generation']
            plant_history = plant_history.asfreq('AS-JAN')
            
            decomposition = seasonal_decompose(plant_history, model='additive', period=2)
            
            fig = decomposition.plot()
            fig.set_size_inches(12, 8)
            for ax in fig.get_axes():
                ax.tick_params(axis='x', rotation=0)
                ax.set_ylabel('')
            fig.suptitle(f'Time-Series Decomposition for Plant {sample_plant_id}', y=0.98, fontsize=18)
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.savefig('visualization_04_timeseries_decomposition.png', dpi=300)
            plt.close()
            print("Generated plot: visualization_04_timeseries_decomposition.png")
        except Exception as e:
            print(f"Time series decomposition failed: {e}. This may be due to missing years for the selected plant.")
        
        try:
            gbt_model_viz = GradientBoostingRegressor(n_estimators=100, random_state=42)
            features_to_fit = ['light_intensity', 'lat', 'lon', 'year']
            gbt_model_viz.fit(train_df[features_to_fit], train_df['generation'])
            fig, ax = plt.subplots(1, 2, figsize=(16, 6))
            fig.suptitle('Partial Dependence Plots for Gradient Boosting Model', fontsize=18)
            PartialDependenceDisplay.from_estimator(gbt_model_viz, train_df[features_to_fit], 
                                                  ['light_intensity', 'year'], ax=ax, 
                                                  line_kw={'color': self.colors['deep_indigo']})
            ax[0].set_title('Effect of Light Intensity'); ax[1].set_title('Effect of Year')
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.savefig('visualization_05_pdp_plots.png', dpi=300)
            plt.close()
            print("Generated plot: visualization_05_pdp_plots.png")
        except Exception as e:
            print(f"Partial dependence plot generation failed: {e}")
        
        try:
            if model_tsrf.attention_weights is not None:
                plant_ids_map = dict(enumerate(train_df['plant_id_str'].unique()))
                target_plant_idx = np.random.randint(0, len(plant_ids_map))
                target_plant_id_str = plant_ids_map[target_plant_idx]
                attention_matrix = model_tsrf.attention_weights[target_plant_idx].cpu().numpy()
                if attention_matrix.shape != (9, 9):
                    raise ValueError(f"Attention matrix shape error: {attention_matrix.shape}")
                years = range(2013, 2022)
                attention_df = pd.DataFrame(attention_matrix, index=years, columns=years)
                
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(attention_df, ax=ax, cmap=self.cmap_sequential_indigo, annot=True, fmt=".2f")
                ax.set_title(f'Temporal Attention Heatmap for Plant ID {target_plant_id_str}', fontsize=18)
                ax.set_xlabel('Key (Contextual Year)'); ax.set_ylabel('Query (Prediction Year)')
                plt.tight_layout()
                plt.savefig('visualization_06_attention_heatmap.png', dpi=300)
                plt.close()
                print("Generated plot: visualization_06_attention_heatmap.png")
            else:
                print("Skipping attention map: No attention weights found.")
        except Exception as e:
            print(f"Attention visualization failed: {e}")
    
    def generate_geospatial_analysis(self, df_final_predictions):
        print("\n--- Generating geospatial analysis ---")
        
        df_final_predictions['predicted_carbon_tsrf'] = df_final_predictions['pred_tsrf'] * 81675
        province_carbon = df_final_predictions.groupby('province_clean')['predicted_carbon_tsrf'].sum().reset_index()
        try:
            china_map = gpd.read_file("https://geo.datav.aliyun.com/areas_v3/bound/100000_full.json")
            china_map['province_clean'] = china_map['name'].apply(clean_province_name)
            map_data = china_map.merge(province_carbon, on='province_clean', how='left')
            fig, ax = plt.subplots(1, 1, figsize=(14, 12))
            map_data.plot(column='predicted_carbon_tsrf', ax=ax, legend=True, cmap=self.cmap_sequential_indigo,
                          missing_kwds={'color': '#f0f0f0', "label": "Missing Data"},
                          legend_kwds={'label': "Estimated Carbon Emissions (Tons)", 'orientation': "horizontal"})
            ax.set_title('Estimated Carbon Emissions from Thermal Power (2022)', fontsize=20)
            ax.set_xlim(73, 135); ax.set_ylim(18, 54); ax.set_axis_off()
            plt.tight_layout()
            plt.savefig('visualization_07_carbon_map.png', dpi=300)
            plt.close()
            print("Generated plot: visualization_07_carbon_map.png")
        except Exception as e:
            print(f"Map generation failed: {e}")
        
        df_final_predictions['error'] = df_final_predictions['pred_tsrf'] - df_final_predictions['generation']
        error_vmin, error_vmax = df_final_predictions['error'].min(), df_final_predictions['error'].max()
        norm = mcolors.TwoSlopeNorm(vmin=error_vmin, vcenter=0, vmax=error_vmax)
        try:
            china_map = gpd.read_file("https://geo.datav.aliyun.com/areas_v3/bound/100000_full.json")
            fig, ax = plt.subplots(1, 1, figsize=(14, 12))
            china_map.plot(ax=ax, color='#e9ecef', edgecolor='white')
            scatter = ax.scatter(df_final_predictions['lon'], df_final_predictions['lat'], s=25,
                                 c=df_final_predictions['error'], cmap=self.cmap_diverging_error, norm=norm, alpha=0.8)
            ax.set_title('TSRF Model: Geographic Prediction Error in 2022', fontsize=20)
            ax.set_xlim(73, 135); ax.set_ylim(18, 54); ax.set_axis_off()
            cbar = fig.colorbar(scatter, ax=ax, shrink=0.5, orientation='horizontal', pad=0.01)
            cbar.set_label('Prediction Error (Blue: Under-predicts, Purple: Over-predicts)')
            plt.tight_layout()
            plt.savefig('visualization_08_geographic_error_map.png', dpi=300)
            plt.close()
            print("Generated plot: visualization_08_geographic_error_map.png")
        except Exception as e:
            print(f"Geographic error map generation failed: {e}")
    
    def load_model(self):
        from models import SpatioTemporalTransformer
        
        try:
            model_tsrf = SpatioTemporalTransformer()
            model_tsrf.load_state_dict(torch.load('tsrf_model_statedict.pth'))
            model_tsrf.eval()
            return model_tsrf
        except Exception as e:
            print(f"[Error] Failed to load model: {e}")
            return None
    
    def run_all_visualizations(self):
        print("--- Running final visualization script ---")
        
        df_results, df_final_predictions, train_df, X_transformer = self.load_data()
        
        model_tsrf = self.load_model()
        if model_tsrf is not None:
            with torch.no_grad():
                _ = model_tsrf(X_transformer)
            if model_tsrf.attention_weights is not None:
                print("Successfully loaded model weights and captured attention data.")
            else:
                print("Failed to capture attention weights.")
        
        self.generate_summary_tables(df_results, df_final_predictions)
        self.generate_comparative_plots(df_results, df_final_predictions)
        self.generate_advanced_analysis(train_df, df_final_predictions, model_tsrf)
        self.generate_geospatial_analysis(df_final_predictions)
        
        print("\n--- All visualization scripts executed successfully.---")

# Create visualizer instance
visualizer = Visualizer()