"""
Script master để chạy toàn bộ pipeline Phase 2 tự động
"""

import os
import sys
import subprocess
from pathlib import Path


def run_script(script_name, description, args=None):
    """Chạy một script Python và hiển thị progress."""
    print(f"\n{'='*70}")
    print(f"{description}")
    print(f"{'='*70}")
    
    cmd = f"python {script_name}"
    if args:
        cmd += " " + " ".join(args)
    
    print(f"Command: {cmd}\n")
    
    result = subprocess.run(cmd, shell=True, capture_output=False, text=True)
    
    if result.returncode != 0:
        print(f"\nERROR: {description} failed!")
        return False
    
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Chay toan bo pipeline Phase 2')
    parser.add_argument('--sample-size', type=int,
                       help='So anh de test (None = tat ca)')
    parser.add_argument('--skip-steps', nargs='+', type=int,
                       help='Bo qua cac buoc (1-6)')
    parser.add_argument('--start-from', type=int, default=1,
                       help='Bat dau tu buoc nao (1-6)')
    parser.add_argument('--resize', type=int, nargs=2, metavar=('H', 'W'),
                       help='Resize anh ve kich thuoc HxW')
    
    args = parser.parse_args()
    
    skip_steps = args.skip_steps if args.skip_steps else []
    start_from = args.start_from
    
    print(f"\n{'='*70}")
    print("PIPELINE PHASE 2 - NHANH 06")
    print("Perception-Fusion Thoi Gian (Severity-based)")
    print(f"{'='*70}\n")
    
    # Bước 1: Lọc dataset
    if 1 not in skip_steps and start_from <= 1:
        if not run_script('01_data_filtering.py', 'Buoc 1: Loc dataset',
                         ['--splits', 'train', 'val']):
            return
    
    # Bước 2: Gán severity labels
    if 2 not in skip_steps and start_from <= 2:
        if not run_script('02_severity_labeling.py', 'Buoc 2: Gan severity labels',
                         ['--no-visualize']):
            return
    
    # Bước 3: Trích xuất features
    if 3 not in skip_steps and start_from <= 3:
        script_args = []
        if args.sample_size:
            script_args.extend(['--sample-size', str(args.sample_size)])
        if args.resize:
            script_args.extend(['--resize', str(args.resize[0]), str(args.resize[1])])
        
        if not run_script('03_feature_extraction.py', 'Buoc 3: Trich xuat features',
                         script_args):
            return
    
    # Bước 4: Train baseline models
    if 4 not in skip_steps and start_from <= 4:
        if not run_script('04_train_baseline.py', 'Buoc 4: Train baseline models',
                         ['--feature-sets', 'f1', 'f2', 'f3', 'f4',
                          '--models', 'svm', 'rf', 'mlp']):
            return
    
    # Bước 5: Train temporal models
    if 5 not in skip_steps and start_from <= 5:
        if not run_script('05_train_temporal.py', 'Buoc 5: Train temporal models',
                         ['--feature-sets', 'f4', '--models', 'svm', 'rf', 'mlp']):
            return
    
    # Bước 6: Evaluation và visualization
    if 6 not in skip_steps and start_from <= 6:
        if not run_script('06_evaluation.py', 'Buoc 6: Danh gia va visualization',
                         ['--plot', 'all']):
            return
    
    print(f"\n{'='*70}")
    print("HOAN THANH PIPELINE!")
    print(f"{'='*70}")
    print("\nCac file ket qua:")
    print("  - data/filtered_images_index.csv")
    print("  - data/severity_labels.csv")
    print("  - data/leaf_features_with_severity.csv")
    print("  - results/baseline_results.csv")
    print("  - results/temporal_results.csv")
    print("  - results/comparison_table.csv")
    print("  - results/confusion_matrices/*.png")
    print("  - results/feature_importance.png")
    print("  - results/tsne_severity.png")


if __name__ == '__main__':
    main()
