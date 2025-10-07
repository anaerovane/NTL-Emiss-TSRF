#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import yaml
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import logging

# Config + environment + filesystem helpers; single logger and single log file.

CONFIG = None

def get_log_path():
    return os.path.join(get_results_dir(), 'evaluation.log')

def setup_environment():
    global CONFIG
    if CONFIG is None:
        CONFIG = load_config()
    warnings.filterwarnings('ignore', category=UserWarning)
    warnings.filterwarnings('ignore', category=FutureWarning)
    font = CONFIG.get('visualization', {}).get('font', 'Arial')
    style = CONFIG.get('visualization', {}).get('style', 'seaborn-v0_8-whitegrid')
    plt.rcParams['font.sans-serif'] = [font]
    plt.rcParams['axes.unicode_minus'] = False
    if style in plt.style.available:
        plt.style.use(style)
    else:
        print(f"Warning: Matplotlib style '{style}' not available. Using default.")
    logger = logging.getLogger('carbon_emission_analysis')
    if not logger.handlers:
        ensure_dir(get_results_dir())
        log_path = get_log_path()
        fh = logging.FileHandler(log_path, encoding='utf-8')
        fh.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(name)s - %(message)s')
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    print("Environment setup complete.")

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")

def print_section_header(title):
    print("\n" + "=" * 50)
    print(f" {title} ")
    print("=" * 50 + "\n")

def print_dataframe_info(df, name="DataFrame"):
    print(f"\n{name} Info:")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"  Data Types:\n{df.dtypes}")
    print(f"  Missing Values: {df.isnull().sum().sum()}")
    print(f"  Sample Data:\n{df.head(3)}")

def get_project_root():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
    return project_root

def get_data_dir():
    return os.path.join(get_project_root(), 'data')

def get_output_dir():
    config = load_config()
    return os.path.join(get_project_root(), config['output_paths']['base_dir'])

def get_figures_dir():
    config = load_config()
    return os.path.join(get_output_dir(), config['output_paths']['figures_dir'])

def get_results_dir():
    config = load_config()
    return os.path.join(get_output_dir(), config['output_paths']['results_dir'])

def get_models_dir():
    config = load_config()
    return os.path.join(get_output_dir(), config['output_paths']['models_dir'])

def get_logs_dir():
    config = load_config()
    return os.path.join(get_output_dir(), config['output_paths']['logs_dir'])

def load_config(config_path=None):
    global CONFIG
    if CONFIG is not None:
        return CONFIG
    if config_path is None:
        config_path = os.path.join(get_project_root(), 'config.yml')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        CONFIG = yaml.safe_load(f)
    return CONFIG