"""
Script kiểm tra tiến độ pipeline Phase 2
"""

import os
import pandas as pd
from pathlib import Path


def check_progress():
    """Kiểm tra tiến độ các bước trong pipeline."""
    print("\n" + "="*70)
    print("KIEM TRA TIEN DO PIPELINE PHASE 2")
    print("="*70)
    
    # Bước 1: Data filtering
    if os.path.exists('data/filtered_images_index.csv'):
        df = pd.read_csv('data/filtered_images_index.csv')
        print(f"\n[OK] Buoc 1: Loc dataset - {len(df)} anh")
    else:
        print("\n[  ] Buoc 1: Loc dataset - Chua hoan thanh")
    
    # Bước 2: Severity labeling
    if os.path.exists('data/severity_labels.csv'):
        df = pd.read_csv('data/severity_labels.csv')
        print(f"[OK] Buoc 2: Gan severity labels - {len(df)} labels")
        print(f"    Phan bo: {df['severity'].value_counts().to_dict()}")
    else:
        print("[  ] Buoc 2: Gan severity labels - Chua hoan thanh")
    
    # Bước 3: Feature extraction
    if os.path.exists('data/leaf_features_with_severity.csv'):
        df = pd.read_csv('data/leaf_features_with_severity.csv')
        total_expected = 21608
        progress = len(df) / total_expected * 100
        status = "OK" if len(df) == total_expected else "RUN"
        print(f"\n[{status}] Buoc 3: Trich xuat features")
        print(f"    Da xu ly: {len(df)} / {total_expected} anh ({progress:.2f}%)")
        
        if len(df) < total_expected:
            print(f"    Dang xu ly... (Con lai: {total_expected - len(df)} anh)")
    else:
        print("\n[  ] Buoc 3: Trich xuat features - Chua hoan thanh")
    
    # Bước 4: Baseline training
    if os.path.exists('results/baseline_results.csv'):
        df = pd.read_csv('results/baseline_results.csv')
        print(f"\n[OK] Buoc 4: Train baseline models - {len(df)} models")
        
        if 'test_accuracy' in df.columns:
            df_class = df[df['model_type'] == 'classification']
            if len(df_class) > 0:
                best = df_class.loc[df_class['test_accuracy'].idxmax()]
                print(f"    Model tot nhat: {best['algorithm'].upper()} + {best['feature_set'].upper()}")
                print(f"    Accuracy: {best['test_accuracy']:.4f}")
    else:
        print("\n[  ] Buoc 4: Train baseline models - Chua hoan thanh")
    
    # Bước 5: Temporal training
    if os.path.exists('results/temporal_results.csv'):
        df = pd.read_csv('results/temporal_results.csv')
        print(f"\n[OK] Buoc 5: Train temporal models - {len(df)} models")
    else:
        print("\n[  ] Buoc 5: Train temporal models - Chua hoan thanh")
    
    # Bước 6: Evaluation
    if os.path.exists('results/comparison_table.csv'):
        print(f"\n[OK] Buoc 6: Evaluation - Da hoan thanh")
    else:
        print("\n[  ] Buoc 6: Evaluation - Chua hoan thanh")
    
    # Models
    models_dir = Path('models')
    if models_dir.exists():
        model_files = list(models_dir.glob('*.pkl'))
        print(f"\n[OK] Models: {len(model_files)} files da luu")
    
    # Report
    if os.path.exists('report_phase2.md'):
        print(f"\n[OK] Bao cao: report_phase2.md da tao")
    else:
        print("\n[ ] Bao cao: Chua tao")
    
    print("\n" + "="*70)


if __name__ == '__main__':
    check_progress()
