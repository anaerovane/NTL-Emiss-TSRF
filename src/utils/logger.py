#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""日志记录模块"""

import logging
import os
from datetime import datetime
from src.utils.helpers import get_logs_dir, ensure_dir

def setup_logger(name='carbon_emission_analysis'):
    """
    设置日志记录器
    
    参数:
        name: 日志记录器名称
        
    返回:
        logger: 配置好的日志记录器
    """
    # 确保日志目录存在
    logs_dir = get_logs_dir()
    ensure_dir(logs_dir)
    
    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # 如果已经有处理器，直接返回
    if logger.handlers:
        return logger
    
    # 创建文件处理器
    log_filename = f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_filepath = os.path.join(logs_dir, log_filename)
    
    file_handler = logging.FileHandler(log_filepath, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 创建格式器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 添加处理器到日志记录器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def log_model_performance(logger, model_name, metrics):
    """
    记录模型性能指标
    
    参数:
        logger: 日志记录器
        model_name: 模型名称
        metrics: 性能指标字典
    """
    logger.info(f"=== {model_name} 模型性能 ===")
    for metric, value in metrics.items():
        if isinstance(value, (int, float)):
            logger.info(f"{metric}: {value:.4f}")
        else:
            logger.info(f"{metric}: {value}")
    logger.info("=" * 30)

def log_training_status(logger, model_name, status, details=None):
    """
    Log model training status
    
    Args:
        logger: Logger instance
        model_name: Model name
        status: Status ('start_training', 'training_complete', 'load_success', 'load_failed')
        details: Additional details
    """
    message = f"{model_name} - {status}"
    if details:
        message += f" - {details}"
    logger.info(message)