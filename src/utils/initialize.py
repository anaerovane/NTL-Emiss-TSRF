#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import shutil

# One-time project bootstrap: create folders and copy sample data if available.

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.helpers import (
    ensure_dir, print_section_header,
    get_data_dir, get_output_dir, get_figures_dir, get_results_dir
)

def main():
    print_section_header("Project Initialization")
    ensure_dir(get_data_dir())
    ensure_dir(get_output_dir())
    ensure_dir(get_figures_dir())
    ensure_dir(get_results_dir())
    # Optional sample data copy (paths may differ on other machines)
    src_dir = '/Users/isaac/Desktop/basecode/basecode0907'
    src_files = [
        '附件1：火力发电厂产能及坐标数据Lecture1.csv',
        '附件1：火力发电厂产能及坐标数据Lecture2.csv'
    ]
    dst_dir = get_data_dir()
    dst_files = [
        '火力发电厂产能及坐标数据Lecture1.csv',
        '火力发电厂产能及坐标数据Lecture2.csv'
    ]
    for src_file, dst_file in zip(src_files, dst_files):
        src_path = os.path.join(src_dir, src_file)
        dst_path = os.path.join(dst_dir, dst_file)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            print(f"Copied: {src_file} -> {dst_file}")
        else:
            print(f"Source file not found: {src_path}")
    print_section_header("Initialization Completed")
    print("Project is ready to run. ")
    print(f"Data dir: {get_data_dir()}")
    print(f"Output dir: {get_output_dir()}")

if __name__ == "__main__":
    main()