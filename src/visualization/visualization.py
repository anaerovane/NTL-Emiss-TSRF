 #!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import matplotlib.patheffects as path_effects
# Unified NIPS/Academic paper style configuration (clean, minimal ticks, international font support)
plt.style.use('default')
plt.rcParams.update({
    # Use international fonts for better compatibility
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Liberation Sans'],
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 9,
    'figure.titlesize': 14,
    'axes.linewidth': 0.9,
    'axes.edgecolor': '#333333',
    'axes.facecolor': '#FFFFFF',
    'figure.facecolor': '#FFFFFF',
    'grid.alpha': 0.25,
    'grid.color': '#DDDDDD',
    'savefig.dpi': 300,
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
    'axes.unicode_minus': False
})

# Use pipeline's unified metric computation to ensure visualizations match reports
try:
    from ..core.evaluation import compute_metrics
except Exception:
    try:
        from src.core.evaluation import compute_metrics
    except Exception:
        compute_metrics = None

# Ensure international font compatibility
def _ensure_international_font():
    import matplotlib.font_manager as fm
    preferred = ['DejaVu Sans', 'Arial', 'Liberation Sans', 'Helvetica']
    available = set([f.name for f in fm.fontManager.ttflist])
    for name in preferred:
        if name in available:
            plt.rcParams['font.sans-serif'] = [name]
            return name
    # If none found, keep current settings and return None
    return None

_detected_font = _ensure_international_font()
if _detected_font is None:
    # Give actionable hint (but don't throw error), still use current font
    print("Warning: Could not find preferred international fonts on this system. Using system default font.")

# Visualization utilities for performance, comparisons, and dashboard.

# NIPS学术会议配色方案 (简洁专业)
ACADEMIC_COLORS = {
    'primary': '#2E3440',     # 深灰蓝 (主色调)
    'secondary': '#5E81AC',   # 中蓝 (次要元素)
    'tertiary': '#81A1C1',    # 浅蓝 (辅助元素)
    'quaternary': '#88C0D0',  # 淡蓝 (背景元素)
    'accent1': '#BF616A',     # 柔和红 (强调)
    'accent2': '#D08770',     # 柔和橙 (警告)
    'accent3': '#EBCB8B',     # 柔和黄 (高亮)
    'accent4': '#0072B2',     # 深蓝 (用于重点)
    'background': '#FFFFFF',  # 纯白背景 (专业论文风格)
    'grid': '#CCCCCC',        # 浅灰网格
    'text': '#333333',        # 深灰文本
    'highlight': '#E69F00',   # 高亮色
    'error': '#CC3311',       # 错误红
    'success': '#117733'      # 成功绿
}

# （已移除重复的 SCIENCE_COLORS 定义以保持配置精简）

# 仪表盘专用配色方案
DASHBOARD_COLORS = {
    'background': '#F8F9FA',  # 浅灰背景
    'panel': '#FFFFFF',       # 白色面板
    'primary': '#1F77B4',     # 主要蓝
    'secondary': '#FF7F0E',   # 次要橙
    'tertiary': '#2CA02C',    # 第三绿
    'quaternary': '#9467BD',  # 第四紫
    'highlight': '#FFD700',   # 金色高亮
    'low': '#2166AC',         # 低值蓝
    'medium': '#FFFFFF',      # 中值白
    'high': '#B2182B',        # 高值红
    'text': '#333333',        # 文本色
    'grid': '#DDDDDD',        # 网格色
    'border': '#AAAAAA'       # 边框色
}

# 自定义渐变色映射
CUSTOM_CMAPS = {
    'blue_red': LinearSegmentedColormap.from_list('blue_red', 
                                                ['#2166AC', '#FFFFFF', '#B2182B']),
    'green_purple': LinearSegmentedColormap.from_list('green_purple', 
                                                   ['#1A9850', '#FFFFBF', '#7B3294']),
    'blue_yellow_red': LinearSegmentedColormap.from_list('blue_yellow_red', 
                                                      ['#2166AC', '#FFFFBF', '#B2182B'])
}

# 优雅配色方案 (用于仪表盘)
ELEGANT_COLORS = {
    'primary': '#4E79A7',     # 主色调蓝
    'secondary': '#F28E2B',   # 次要橙色
    'tertiary': '#59A14F',    # 第三绿色
    'light': '#B6CAE4',       # 浅蓝色
    'dark': '#2A4C70',        # 深蓝色
    'accent': '#E15759',      # 强调红色
    'neutral': '#76B7B2',     # 中性绿蓝
    'dark_gray': '#4D4D4D',   # 深灰色
    'light_gray': '#F0F0F0',  # 浅灰色
    'warning': '#F1CE63',     # 警告黄色
    'error': '#E15759',       # 错误红色
    'success': '#59A14F'      # 成功绿色
}

# 已通过上方统一配置设置所需样式，移除重复配置以保持一致性

# 创建仪表盘风格函数
def create_gauge_chart(value, min_val, max_val, title, output_path=None, threshold_ranges=None, ax=None):
    """
    创建仪表盘风格图表
    
    参数:
    - value: 当前值
    - min_val: 最小值
    - max_val: 最大值
    - title: Chart title
    - output_path: 输出路径 (可选)
    - threshold_ranges: 阈值范围列表，格式为[(value, color, label), ...] (可选)
    - ax: 现有的matplotlib轴对象 (可选)
    
    返回:
    - matplotlib轴对象
    """
    # 默认阈值范围
    if threshold_ranges is None:
        threshold_ranges = [
            (0.33, DASHBOARD_COLORS['low'], 'Low'),
            (0.67, DASHBOARD_COLORS['medium'], 'Medium'),
            (1.0, DASHBOARD_COLORS['high'], 'High')
        ]
    
    # 创建图表
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4), subplot_kw={'polar': True})
    
    # 设置角度范围 (从 -150 到 150 度)
    start_angle = -150
    end_angle = 150
    
    # 转换为弧度
    start_angle_rad = np.radians(start_angle)
    end_angle_rad = np.radians(end_angle)
    
    # 计算角度范围
    angle_range = end_angle_rad - start_angle_rad
    
    # 归一化值
    norm_value = (value - min_val) / (max_val - min_val)
    norm_value = max(0, min(1, norm_value))  # 确保在 [0, 1] 范围内
    
    # 计算指针角度
    pointer_angle = start_angle_rad + norm_value * angle_range
    
    # 绘制仪表盘背景
    prev_threshold = 0
    for threshold, color, label in threshold_ranges:
        # 计算扇形角度
        segment_start = start_angle_rad + prev_threshold * angle_range
        segment_end = start_angle_rad + threshold * angle_range
        
        # 绘制扇形
        ax.bar(
            (segment_start + segment_end) / 2,  # 角度
            0.8,                               # 半径
            width=(segment_end - segment_start),
            bottom=0.2,                        # 内半径
            color=color,
            alpha=0.7,
            edgecolor='white',
            linewidth=2
        )
        
        # 更新前一个阈值
        prev_threshold = threshold
    
    # 绘制指针
    ax.plot([0, pointer_angle], [0, 0.75], 'k-', linewidth=3, color=DASHBOARD_COLORS['text'])
    ax.scatter(pointer_angle, 0.75, s=100, color=DASHBOARD_COLORS['text'], zorder=10)
    
    # 添加数值标签
    # 不显示数值标签（学术风格）
    
    # 设置刻度
    ax.set_xticks([])
    ax.set_yticks([])
    
    # 隐藏最小/最大数值标签以避免图中出现数字
    
    # 添加标题
    ax.set_title(title, y=1.2, fontsize=14, fontweight='bold')
    
    # 隐藏不必要的元素
    ax.spines['polar'].set_visible(False)
    ax.grid(False)
    
    # 设置y轴范围
    ax.set_ylim(0, 1)
    
    # 保存图表
    if output_path:
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Gauge chart saved to {output_path}")
    
    return ax

def create_kpi_card(value, title, unit="", target=None, previous=None, ax=None, color=None):
    """
    创建KPI指标卡片
    
    参数:
    - value: 当前值
    - title: Metric title
    - unit: 单位 (可选)
    - target: 目标值 (可选)
    - previous: 上一期值 (可选)
    - ax: 现有的matplotlib轴对象 (可选)
    - color: 指标颜色 (可选)
    
    返回:
    - matplotlib轴对象
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 3))
    
    if color is None:
        color = DASHBOARD_COLORS['primary']
    
    # 设置背景
    ax.set_facecolor(DASHBOARD_COLORS['panel'])
    
    # 隐藏轴和刻度
    ax.axis('off')
    
    # 添加标题
    ax.text(0.5, 0.85, title, ha='center', va='center', fontsize=12, 
            fontweight='bold', color=DASHBOARD_COLORS['text'])
    
    # 为符合学术会议的简洁风格：不在卡片上显示任何具体数字
    # 用一个视觉进度条来表达相对大小（当value为数值时）
    try:
        numeric_value = float(value) if isinstance(value, str) else float(value)
        if target and isinstance(target, (int, float)) and target != 0:
            ratio = max(0.0, min(1.0, numeric_value / target))
        else:
            # 如果没有目标，将value映射到[0,1]区间（避免除以0）
            ratio = max(0.0, min(1.0, numeric_value / (numeric_value + 1e-6)))
    except Exception:
        ratio = 0.0

    # 绘制进度条（仅视觉，不显示数值）
    bar_x = 0.12
    bar_y = 0.4
    bar_width = 0.76
    bar_height = 0.18
    # 使用 matplotlib.patches.Rectangle 并正确添加到轴对象上
    bg_rect = mpatches.Rectangle((bar_x, bar_y), bar_width, bar_height, transform=ax.transAxes,
                                 facecolor=ELEGANT_COLORS['light_gray'], edgecolor=DASHBOARD_COLORS['border'], zorder=1)
    fg_rect = mpatches.Rectangle((bar_x, bar_y), bar_width * ratio, bar_height, transform=ax.transAxes,
                                 facecolor=color, edgecolor='none', zorder=2)
    ax.add_patch(bg_rect)
    ax.add_patch(fg_rect)

    # 不显示任何坐标轴和数值文本
    ax.axis('off')
    
    # 添加边框
    ax.patch.set_edgecolor(DASHBOARD_COLORS['border'])
    ax.patch.set_linewidth(1)
    
    return ax

def create_bullet_chart(value, target, ranges, title, ax=None, color=None, output_path=None):
    """
    创建子弹图 (Bullet Chart) - 适合展示单一指标与目标的对比
    
    参数:
    - value: 当前值
    - target: 目标值
    - ranges: 范围列表，例如 [(0, 50, 'poor'), (50, 75, 'average'), (75, 100, 'good')]
    - title: Chart title
    - ax: 现有的matplotlib轴对象 (可选)
    - color: 指标颜色 (可选)
    - output_path: 输出路径 (可选)
    
    返回:
    - matplotlib轴对象
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 2))
    
    if color is None:
        color = DASHBOARD_COLORS['primary']
    
    # 设置背景
    ax.set_facecolor('white')
    
    # 绘制范围背景
    max_range = max([r[1] for r in ranges])
    for start, end, label in ranges:
        ax.barh(0, end - start, left=start, height=0.5,
                color=ELEGANT_COLORS.get('light_gray', DASHBOARD_COLORS['grid']), alpha=0.3 + 0.2 * (end / max_range),
                edgecolor='white', linewidth=1)
    
    # Draw actual value bar
    ax.barh(0, value, height=0.3, color=color, alpha=0.8)
    
    # 绘制目标线
    ax.axvline(target, color=DASHBOARD_COLORS['secondary'], linestyle='-', 
               linewidth=2, alpha=0.8)
    
    # 不显示数值标签（学术风格）
    
    # 设置轴
    ax.set_yticks([])
    ax.set_xlim(0, max_range * 1.1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    
    # 添加标题
    ax.set_title(title, fontsize=12, fontweight='bold', loc='left')
    
    # 保存图表
    if output_path:
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Bullet chart saved to {output_path}")
    
    return ax

def plot_model_performance(actual, predicted, r2_val, model_name, output_path):
    """Academic style model performance visualization"""
    # Calculate other metrics
    errors = predicted - actual
    abs_errors = np.abs(errors)
    # Relative error percentage: be robust to actual == 0 by using nan
    with np.errstate(divide='ignore', invalid='ignore'):
        rel_errors = np.where(actual != 0, abs_errors / actual * 100, np.nan)

    mae = np.nanmean(abs_errors)
    rmse = np.sqrt(np.nanmean(errors**2))
    mape = np.nanmean(rel_errors)
    
    # Create canvas - academic style
    fig, ax = plt.subplots(figsize=(8, 6), facecolor='white')
    
    # 简洁的标题 (在图中显示传入的 R² 以确保可视化与报告一致)
    ax.set_title(f'{model_name} Model Performance', fontsize=12, fontweight='normal', pad=20)
    # Show a small KPI box with the exact metrics (R² comes from r2_val to match report)
    # compute local R2 for cross-check (use sklearn to match report calculation)
    try:
        from sklearn.metrics import r2_score as _r2
        local_r2 = _r2(actual, predicted)
    except Exception:
        local_r2 = np.nan

    kpi_text = f"R²(report): {r2_val:.4f}\nR²(local): {local_r2:.4f}\nMAE: {mae:.4f}\nRMSE: {rmse:.4f}\nMAPE: {mape:.2f}%"
    ax.text(0.98, 0.02, kpi_text, transform=ax.transAxes, fontsize=9, va='bottom', ha='right',
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    
    # 计算回归线
    z = np.polyfit(actual, predicted, 1)
    p = np.poly1d(z)
    x_fit = np.linspace(actual.min(), actual.max(), 100)
    y_fit = p(x_fit)
    
    # 学术风格散点图
    ax.scatter(actual, predicted, s=30, alpha=0.6, 
              color=ACADEMIC_COLORS['primary'], edgecolors='none')
    
    # 绘制回归线
    ax.plot(x_fit, y_fit, color=ACADEMIC_COLORS['secondary'], linewidth=1.5, 
            label='Fitted line')
    
    # 绘制完美预测线
    ax.plot([actual.min(), actual.max()], [actual.min(), actual.max()],
           color=ACADEMIC_COLORS['accent1'], linestyle='--', linewidth=1,
           label='Perfect prediction')
    
    # 学术风格图表装饰
    ax.set_xlabel('Actual Carbon Emissions', fontsize=10)
    ax.set_ylabel('Predicted Carbon Emissions', fontsize=10)
    ax.legend(loc='lower right', frameon=False)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    
    # 移除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Model performance visualization saved to {output_path}")

def plot_error_distribution(errors, model_name, output_path):
    """Enhanced error distribution visualization with histogram and kernel density estimation"""
    fig, ax = plt.subplots(figsize=(12, 7))

    # 绘制直方图和核密度曲线
    n, bins, patches = ax.hist(errors, bins=20, density=True, alpha=0.7,
                              color=DASHBOARD_COLORS['primary'], edgecolor='white', linewidth=1.5)

    from scipy.stats import gaussian_kde
    kde = gaussian_kde(errors)
    x = np.linspace(errors.min(), errors.max(), 300)
    ax.plot(x, kde(x), color=ACADEMIC_COLORS['secondary'], linewidth=1.5, label='Kernel Density')

    # 添加均值/中位线和1 std 范围（不显示具体数字）
    mean_error = np.mean(errors)
    median_error = np.median(errors)
    std_error = np.std(errors)
    ax.axvline(mean_error, color=ACADEMIC_COLORS['accent1'], linestyle='--', linewidth=1, label='Mean')
    ax.axvline(median_error, color=ACADEMIC_COLORS['tertiary'], linestyle=':', linewidth=1, label='Median')
    ax.axvspan(mean_error - std_error, mean_error + std_error, facecolor=ACADEMIC_COLORS['primary'], alpha=0.1, label='±1 Std Dev')

    # 装饰：保留标题与图例，但隐藏轴数值
    ax.set_xlabel('Prediction Error', fontsize=10)
    ax.set_ylabel('Density', fontsize=10)
    ax.set_title(f'{model_name} Error Distribution', fontsize=12, fontweight='normal')
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='both', labelbottom=False, labelleft=False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Error distribution visualization saved to {output_path}")

def plot_provincial_comparison(province_results, output_path):
    """Academic style provincial comparison visualization"""
    # 准备数据
    df_sorted = province_results.sort_values('carbon_emissions', ascending=False)
    
    # Create canvas - academic style
    fig, ax = plt.subplots(figsize=(12, 8), facecolor='white')
    
    # 设置位置和宽度
    x = np.arange(len(df_sorted))
    width = 0.35
    
    # 绘制条形图 - 学术风格
    rects1 = ax.bar(x - width/2, df_sorted['carbon_emissions'], width,
                   label='Actual', color=ACADEMIC_COLORS['primary'],
                   edgecolor='white', linewidth=0.5, alpha=0.8)
    
    rects2 = ax.bar(x + width/2, df_sorted['predicted_lstm'], width,
                   label='Predicted', color=ACADEMIC_COLORS['secondary'],
                   edgecolor='white', linewidth=0.5, alpha=0.8)
    
    # 学术风格不显示数字标签
    
    # 学术风格图表装饰
    ax.set_xticks(x)
    ax.set_xticklabels(df_sorted['province'], rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Carbon Emissions', fontsize=10)
    ax.set_title('Provincial Carbon Emissions Comparison', fontsize=12, fontweight='normal', pad=15)
    
    # 简洁图例
    ax.legend(loc='upper right', frameon=False, fontsize=9)
    
    # 网格线
    ax.grid(True, alpha=0.3, axis='y', linewidth=0.5)
    
    # 移除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Provincial comparison visualization saved to {output_path}")

def plot_model_comparison(metrics_list, output_path):
    """Academic style model comparison visualization"""
    # 准备数据
    metrics_df = pd.DataFrame(metrics_list)
    metrics_df = metrics_df.sort_values('r2', ascending=False)
    
    # 创建画布
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8), facecolor='white')
    fig.suptitle('Model Performance Comparison', fontsize=14, fontweight='normal', y=0.95)
    
    # 定义指标
    metrics = ['r2', 'mae', 'rmse', 'mape']
    titles = ['R² Score', 'MAE', 'RMSE', 'MAPE']
    axes = [ax1, ax2, ax3, ax4]
    
    # 绘制每个指标的条形图
    for i, (metric, title, ax) in enumerate(zip(metrics, titles, axes)):
        # 排序数据
        if metric == 'r2':
            sorted_df = metrics_df.sort_values(metric, ascending=False)
        else:
            sorted_df = metrics_df.sort_values(metric, ascending=True)
        
        # 绘制条形图
        bars = ax.bar(range(len(sorted_df)), sorted_df[metric], 
                     color=ACADEMIC_COLORS['primary'], alpha=0.7, 
                     edgecolor='white', linewidth=0.5)
        
        # 设置标签和标题
        ax.set_xticks(range(len(sorted_df)))
        ax.set_xticklabels(sorted_df['model_name'], rotation=45, ha='right', fontsize=9)
        ax.set_ylabel(title, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='normal')
        
        # 网格和边框
        ax.grid(True, alpha=0.3, axis='y', linewidth=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Model comparison visualization saved to {output_path}")
    

def create_model_performance_dashboard(df_results, best_model_col, best_model_name, output_path):
    """创建模型效果展示仪表盘（AAAI风格，纯图片输出，无表格）。

    布局概述：
    - 大图：时间序列对比（左上，跨两行）
    - 右上：预测 vs 实际（密度/回归/1:1线）
    - 右中：残差分布（直方图 + KDE + 箱线）
    - 左下：省份按相对误差排序的条形图（只显示前20）
    - 底部：简洁KPI文本框（不使用表格）
    """

    # 彻底简化为严格的 3 面板：左为 Pred vs Actual（大），右上为 Time Series，右下为 Residuals
    sns.set_style('white')
    sns.set_context('paper')

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'SimHei'],
        'font.size': 11,
        'figure.dpi': 300
    })

    # 顶会风格配色：深靛/石板蓝 + 青灰 + 点睛暖金
    palette = {
        'dark': '#0B2545',    # 深靛
        'steel': '#2E6F9E',   # 钢蓝
        'teal': '#2A9D8F',    # 青绿
        'gold': '#E9A23B'     # 点睛金
    }

    fig = plt.figure(figsize=(14, 8), facecolor='white')
    gs = GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.25)

    # 数据准备
    x_data = df_results['carbon_emissions'].values
    y_data = df_results[best_model_col].values
    errors = y_data - x_data
    abs_errors = np.abs(errors)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel_errors = np.where(x_data != 0, abs_errors / x_data * 100, np.nan)

    # 左大图：Pred vs Actual（占两行）
    ax_left = fig.add_subplot(gs[:, 0])
    try:
        sns.kdeplot(x=x_data, y=y_data, levels=6, thresh=0.05, cmap='Blues', fill=True, alpha=0.25, ax=ax_left)
    except Exception:
        pass

    sc = ax_left.scatter(x_data, y_data, c=abs_errors, cmap='viridis', s=44, edgecolor='white', linewidth=0.6, zorder=6)
    # 1:1 线
    mn = min(np.nanmin(x_data), np.nanmin(y_data))
    mx = max(np.nanmax(x_data), np.nanmax(y_data))
    ax_left.plot([mn, mx], [mn, mx], color=palette['gold'], linestyle='--', lw=1.6, zorder=5)

    # 回归/趋势线
    try:
        coef = np.polyfit(x_data, y_data, 1)
        poly = np.poly1d(coef)
        xs = np.linspace(mn, mx, 200)
        ax_left.plot(xs, poly(xs), color=palette['dark'], lw=1.8, alpha=0.9, zorder=7)
    except Exception:
        pass

    ax_left.set_title('Predicted vs Actual — Density + Trend', fontsize=16, fontweight='bold')
    ax_left.set_xlabel('Actual', fontsize=12)
    ax_left.set_ylabel('Predicted', fontsize=12)
    cbar = fig.colorbar(sc, ax=ax_left, pad=0.02)
    cbar.set_label('Absolute Error', fontsize=11)
    ax_left.grid(alpha=0.12)

    # 右上：时间序列对比（紧凑，单行）
    ax_rt = fig.add_subplot(gs[0, 1])
    idx = np.arange(len(df_results))
    ax_rt.plot(idx, x_data, '-', color=palette['dark'], lw=2.2, label='Actual')
    ax_rt.plot(idx, y_data, '--', color=palette['steel'], lw=2.0, label='Predicted')
    ax_rt.fill_between(idx, y_data - 1.0 * np.nanstd(errors), y_data + 1.0 * np.nanstd(errors), color=palette['steel'], alpha=0.12)
    ax_rt.set_title('Time Series — Actual vs Predicted', fontsize=13, fontweight='bold')
    ax_rt.set_xlabel('Index')
    ax_rt.set_ylabel('Carbon Emissions')
    ax_rt.legend(frameon=False)
    ax_rt.grid(alpha=0.12)

    # 右下：残差分布（KDE + 小提琴结合箱线）
    ax_rb = fig.add_subplot(gs[1, 1])
    sns.violinplot(data=errors, inner='quartile', color=palette['teal'], ax=ax_rb)
    ax_rb.axvline(0, color='k', linestyle='--', lw=1.0)
    ax_rb.set_title('Residual Distribution', fontsize=13, fontweight='bold')
    ax_rb.set_xlabel('Residual (Predicted - Actual)')
    ax_rb.grid(alpha=0.12)

    # 精简 KPI 标注直接放在右上子图上方（避免额外面板）
    if compute_metrics is not None:
        _metrics = compute_metrics(x_data, y_data)
        mae = _metrics.get('mae', np.nan)
        rmse = _metrics.get('rmse', np.nan)
        r2 = _metrics.get('r2', np.nan)
        mape = _metrics.get('mape', np.nan)
    else:
        # Fallback: simple local computations (should not be used in normal pipeline)
        mae = np.nanmean(abs_errors)
        rmse = np.sqrt(np.nanmean(errors**2))
        denom = np.nansum((x_data - np.nanmean(x_data))**2)
        r2 = 1 - np.nansum(errors**2) / denom if denom != 0 else np.nan
        mape = np.nanmean(np.where(x_data != 0, abs_errors / x_data * 100, np.nan))

    kpi_str = f"MAE: {mae:.2f}\nRMSE: {rmse:.2f}\nR²(approx): {r2:.3f}\nMAPE: {mape:.2f}%"
    ax_rt.text(0.02, 0.95, kpi_str, transform=ax_rt.transAxes, fontsize=10, va='top', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Three-chart simplified model dashboard saved to {output_path}")

def create_model_comparison_dashboard(metrics_list, output_path):
    """创建AAAI级别的高级学术模型对比仪表盘"""
    # 设置学术级别的matplotlib参数
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'axes.linewidth': 1.2,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.8,
        'legend.frameon': True,
        'legend.fancybox': True,
        'legend.shadow': True,
        'figure.dpi': 300
    })
    
    # 创建图形布局
    fig = plt.figure(figsize=(24, 18), facecolor='white')
    gs = GridSpec(4, 6, figure=fig, hspace=0.35, wspace=0.4, 
                 left=0.06, right=0.94, top=0.92, bottom=0.08)
    
    # 学术配色方案
    colors = ['#1f4e79', '#c5504b', '#70ad47', '#ffc000', '#7030a0', '#4472c4']
    
    # 准备数据
    metrics_df = pd.DataFrame(metrics_list)
    
    # 1. 模型性能综合散点图 (左上大图) - 升级为AAAI级别的可视化
    ax1 = fig.add_subplot(gs[0:2, 0:3])

    # 数据与可视化参数
    x = metrics_df['mae'].values
    y = metrics_df['rmse'].values
    r2_vals = metrics_df['r2'].values

    # 规范化并计算点的大小（R²越大越显著）
    r2_min, r2_max = r2_vals.min(), r2_vals.max()
    if r2_max - r2_min <= 0:
        sizes = np.full_like(r2_vals, 200.0)
    else:
        sizes = 150 + 1200 * (r2_vals - r2_min) / (r2_max - r2_min)

    # 密度等高线（背景） - 使用 seaborn kdeplot 填充以展示点云密度
    try:
        sns.kdeplot(x=x, y=y, ax=ax1, cmap='RdYlBu_r', levels=5, thresh=0.05, alpha=0.35, fill=True, zorder=1)
    except Exception:
        # 在极少数 matplotlib/seaborn 版本中 fill 参数可能不可用
        try:
            sns.kdeplot(x=x, y=y, ax=ax1, cmap='RdYlBu_r', levels=5, alpha=0.35, zorder=1)
        except Exception:
            pass

    # 绘制主散点（带边框以增强对比）
    scatter = ax1.scatter(x, y, s=sizes, c=r2_vals, cmap='viridis', edgecolors='black', linewidth=0.8, alpha=0.95, zorder=5)

    # 趋势线（多项式拟合，能展示总体倾向）
    try:
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        x_fit = np.linspace(x.min(), x.max(), 200)
        ax1.plot(x_fit, p(x_fit), color='#FFA500', linestyle='--', linewidth=2.0, zorder=6, label='Trend')
    except Exception:
        pass

    # 为每个点添加标签，使用描边提高可读性（学术海报常用）
    for i, row in metrics_df.iterrows():
        tx = ax1.text(row['mae'], row['rmse'], row['model_name'], fontsize=9, weight='bold', zorder=7,
                      ha='left', va='bottom')
        tx.set_path_effects([path_effects.Stroke(linewidth=2.2, foreground='white'), path_effects.Normal()])

    # 高亮最佳模型（按 R²）
    best_idx = int(metrics_df['r2'].idxmax())
    bx, by = x[best_idx], y[best_idx]
    ax1.scatter([bx], [by], s= sizes[best_idx] * 1.8, facecolors='none', edgecolors='#CC3311', linewidth=2.2, zorder=8)
    ax1.annotate(f"Best: {metrics_df.loc[best_idx, 'model_name']}", xy=(bx, by), xytext=(10, -20), textcoords='offset points',
                 fontsize=10, fontweight='bold', color='#CC3311', zorder=9,
                 arrowprops=dict(arrowstyle='->', color='#CC3311', lw=1.5))

    # 标签与标题
    ax1.set_xlabel('Mean Absolute Error (MAE)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Root Mean Square Error (RMSE)', fontsize=13, fontweight='bold')
    ax1.set_title('Model Performance Landscape\n(Bubble size ∝ R² Score; Density background & trend)', fontsize=15, fontweight='bold', pad=20)

    # 颜色条（R²）
    cbar1 = fig.colorbar(scatter, ax=ax1, shrink=0.8, pad=0.02)
    cbar1.set_label('R² Score', rotation=270, labelpad=20, fontsize=12, fontweight='bold')

    # 添加边缘直方图（MAE 在顶部，RMSE 在右侧）以展示边缘分布
    pos = ax1.get_position()
    ax_histx = fig.add_axes([pos.x0, pos.y1 + 0.01, pos.width, 0.12], sharex=ax1)
    ax_histy = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.12, pos.height], sharey=ax1)

    ax_histx.hist(x, bins=10, color='#9AAFE6', edgecolor='white')
    ax_histy.hist(y, bins=10, orientation='horizontal', color='#9AAFE6', edgecolor='white')

    # 清理边缘图的刻度与标签以保持整洁
    ax_histx.tick_params(axis='x', labelrotation=0, labelbottom=False)
    ax_histx.set_yticks([])
    ax_histx.spines['top'].set_visible(False)
    ax_histx.spines['right'].set_visible(False)
    ax_histx.spines['left'].set_visible(False)

    ax_histy.tick_params(axis='y', labelleft=False)
    ax_histy.set_xticks([])
    ax_histy.spines['top'].set_visible(False)
    ax_histy.spines['right'].set_visible(False)
    ax_histy.spines['bottom'].set_visible(False)

    
    # 2. 性能指标雷达图 (右上)
    ax2 = fig.add_subplot(gs[0, 3:5], projection='polar')
    
    # 准备雷达图数据
    categories = ['Accuracy\n(R²)', 'Precision\n(1-MAE/100)', 'Consistency\n(1-RMSE/100)', 
                 'Efficiency\n(1-MAPE/100)', 'Overall\nPerformance']
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    # 为每个模型绘制雷达图
    for i, (_, row) in enumerate(metrics_df.iterrows()):
        if i >= 3:  # 只显示前3个模型避免过于拥挤
            break
            
        values = [
            row['r2'],
            max(0, 1 - row['mae'] / 50),
            max(0, 1 - row['rmse'] / 50),
            max(0, 1 - row['mape'] / 100),
            (row['r2'] + max(0, 1 - row['mae'] / 50) + max(0, 1 - row['rmse'] / 50)) / 3
        ]
        values += values[:1]
        
        ax2.plot(angles, values, 'o-', linewidth=2.5, label=row['model_name'], 
                color=colors[i], markersize=6)
        ax2.fill(angles, values, alpha=0.15, color=colors[i])
    
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(categories, fontsize=10)
    ax2.set_ylim(0, 1)
    ax2.set_title('Multi-Dimensional Performance Analysis', 
                 fontsize=13, fontweight='bold', pad=30)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. 真实误差分布图 (右上角)
    ax3 = fig.add_subplot(gs[0, 5])
    
    # 使用真实的预测误差数据
    if 'predictions' in locals() and predictions:
        error_distributions = []
        model_names = []
        for model_name, pred_data in predictions.items():
            if 'residuals' in pred_data:
                error_distributions.append(pred_data['residuals'])
                model_names.append(model_name)
        
        if error_distributions:
            parts = ax3.violinplot(error_distributions, positions=range(len(error_distributions)), 
                                  showmeans=True, showmedians=True)
            
            # 设置小提琴图颜色
            for i, pc in enumerate(parts['bodies']):
                pc.set_facecolor(colors[i % len(colors)])
        else:
            # 如果没有残差数据，显示简单的条形图
            ax3.bar(range(len(metrics_df)), metrics_df['mae'], 
                   color=[colors[i % len(colors)] for i in range(len(metrics_df))])
    else:
        # 如果没有预测数据，显示简单的条形图
        ax3.bar(range(len(metrics_df)), metrics_df['mae'], 
               color=[colors[i % len(colors)] for i in range(len(metrics_df))])
    
    ax3.set_xticks(range(len(metrics_df)))
    ax3.set_xticklabels([m[:8] for m in metrics_df['model_name']], rotation=45, fontsize=9)
    ax3.set_ylabel('Error Distribution', fontsize=11, fontweight='bold')
    ax3.set_title('Error Variability', fontsize=12, fontweight='bold')
    
    # 4. 性能趋势热力图 (左下)
    ax4 = fig.add_subplot(gs[1, 3:])
    
    # 创建性能矩阵
    metrics_names = ['R²', 'MAE⁻¹', 'RMSE⁻¹', 'MAPE⁻¹', 'Overall']
    performance_matrix = []
    
    for _, row in metrics_df.iterrows():
        normalized_row = [
            row['r2'],
            1 - row['mae'] / metrics_df['mae'].max(),
            1 - row['rmse'] / metrics_df['rmse'].max(),
            1 - row['mape'] / metrics_df['mape'].max(),
            (row['r2'] + (1 - row['mae'] / metrics_df['mae'].max()) + 
             (1 - row['rmse'] / metrics_df['rmse'].max())) / 3
        ]
        performance_matrix.append(normalized_row)
    
    performance_matrix = np.array(performance_matrix)
    
    im = ax4.imshow(performance_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    
    # 添加数值标注
    for i in range(len(metrics_df)):
        for j in range(len(metrics_names)):
            text = ax4.text(j, i, f'{performance_matrix[i, j]:.2f}',
                           ha="center", va="center", color="black", fontweight='bold')
    
    ax4.set_xticks(range(len(metrics_names)))
    ax4.set_xticklabels(metrics_names, fontsize=11, fontweight='bold')
    ax4.set_yticks(range(len(metrics_df)))
    ax4.set_yticklabels(metrics_df['model_name'], fontsize=11)
    ax4.set_title('Comprehensive Performance Matrix', fontsize=13, fontweight='bold')
    
    # 添加颜色条
    cbar2 = plt.colorbar(im, ax=ax4, shrink=0.8, pad=0.02)
    cbar2.set_label('Normalized Performance Score', rotation=270, labelpad=20, 
                   fontsize=11, fontweight='bold')
    
    # 5. 模型排名条形图 (左下)
    ax5 = fig.add_subplot(gs[2, 0:2])
    
    # 按R²排序
    sorted_df = metrics_df.sort_values('r2', ascending=True)
    
    bars = ax5.barh(range(len(sorted_df)), sorted_df['r2'], 
                   color=[colors[i % len(colors)] for i in range(len(sorted_df))],
                   alpha=0.8, edgecolor='white', linewidth=1)
    
    ax5.set_yticks(range(len(sorted_df)))
    ax5.set_yticklabels(sorted_df['model_name'], fontsize=11)
    ax5.set_xlabel('Composite Performance Score', fontsize=12, fontweight='bold')
    ax5.set_title('Model Ranking by Composite Score', fontsize=13, fontweight='bold')
    
    # 添加数值标签
    for i, (bar, score) in enumerate(zip(bars, sorted_df['r2'])):
        ax5.text(score + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{score:.3f}', va='center', fontweight='bold')
    
    # 6. 详细指标对比表格 (右下)
    ax6 = fig.add_subplot(gs[2, 2:])
    ax6.axis('tight')
    ax6.axis('off')
    
    # 创建表格数据
    table_data = []
    for _, row in metrics_df.iterrows():
        table_data.append([
            row['model_name'],
            f"{row['r2']:.4f}",
            f"{row['mae']:.4f}",
            f"{row['rmse']:.4f}",
            f"{row['mape']:.2f}%"
        ])
    
    table = ax6.table(cellText=table_data,
                     colLabels=['Model', 'R²', 'MAE', 'RMSE', 'MAPE'],
                     cellLoc='center',
                     loc='center',
                     bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # 设置表格样式
    for i in range(len(table_data) + 1):
        for j in range(5):
            cell = table[(i, j)]
            if i == 0:  # 表头
                cell.set_facecolor('#4472c4')
                cell.set_text_props(weight='bold', color='white')
            else:
                cell.set_facecolor('#f8f9fa' if i % 2 == 0 else 'white')
                cell.set_text_props(weight='normal')
    
    ax6.set_title('Detailed Performance Metrics', fontsize=13, fontweight='bold', pad=20)
    
    # 7. 时间序列预测对比 (底部)
    ax7 = fig.add_subplot(gs[3, :])
    
    # 使用真实的时间序列数据
    if 'time_series_data' in locals() and time_series_data:
        # 获取真实的时间序列数据
        years = time_series_data['years']
        true_values = time_series_data['true_values']
        
        # 绘制真实值
        ax7.plot(years, true_values, 'ko-', linewidth=3, markersize=8, 
                label='Observed Data', zorder=10)
        
        # 绘制各模型预测值
        for i, (model_name, pred_data) in enumerate(predictions.items()):
            if 'y_pred' in pred_data:
                y_pred = pred_data['y_pred']
                r2 = metrics_df.loc[metrics_df['model_name'] == model_name, 'r2'].iloc[0]
                
                ax7.plot(years, y_pred, 'o-', linewidth=2.5, markersize=6,
                        label=f"{model_name} (R²={r2:.4f})",
                        color=colors[i % len(colors)], alpha=0.8)
    else:
        # 如果没有时间序列数据，显示提示信息
        ax7.text(0.5, 0.5, 'No time series data available', 
                 transform=ax7.transAxes, ha='center', va='center', fontsize=14)
        # No time series data available — skip plotting confidence intervals or predictions
    
    ax7.set_xlabel('Year', fontsize=14, fontweight='bold')
    ax7.set_ylabel('Carbon Emissions (Mt CO₂ eq.)', fontsize=14, fontweight='bold')
    ax7.set_title('Carbon Emission Prediction Comparison with Confidence Intervals', 
                 fontsize=16, fontweight='bold', pad=20)
    ax7.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=11)
    ax7.grid(True, alpha=0.3)
    
    # 添加统计信息文本框
    best_model = metrics_df.loc[metrics_df['r2'].idxmax()]
    textstr = f'''Performance Summary:
Best Model: {best_model['model_name']} (R² = {best_model['r2']:.4f})
MAE: {best_model['mae']:.4f}
RMSE: {best_model['rmse']:.4f}
MAPE: {best_model['mape']:.2f}%'''
    
    props = dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
    ax7.text(0.02, 0.98, textstr, transform=ax7.transAxes, fontsize=11,
            verticalalignment='top', bbox=props)
    
    # 添加整体标题
    fig.suptitle('Carbon Emission Analysis: Comprehensive Model Performance Dashboard', 
                fontsize=20, fontweight='bold', y=0.96)
    
    # 添加子标题
    fig.text(0.5, 0.93, 'Advanced Machine Learning Model Comparison and Evaluation', 
            ha='center', fontsize=14, style='italic')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', 
               edgecolor='none', format='png')
    plt.close()
    
    # 重置matplotlib参数
    plt.rcdefaults()
    
    print(f"AAAI-level advanced model comparison dashboard saved to {output_path}")

def plot_geospatial_analysis(province_results, df_panel, output_path):
    """地理空间分析绘图 - 简化版本，跳过地图绘制"""
    print("None")
    return