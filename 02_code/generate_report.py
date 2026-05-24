"""
Script tạo báo cáo tổng hợp cho Phase 2
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime


def load_results(baseline_file='results/baseline_results.csv',
                temporal_file='results/temporal_results.csv'):
    """Load tất cả kết quả."""
    df_baseline = None
    df_temporal = None
    
    if os.path.exists(baseline_file):
        df_baseline = pd.read_csv(baseline_file)
    
    if os.path.exists(temporal_file):
        df_temporal = pd.read_csv(temporal_file)
    
    return df_baseline, df_temporal


def load_dataset_info(severity_file='data/severity_labels.csv',
                     features_file='data/leaf_features_with_severity.csv'):
    """Load thông tin dataset."""
    info = {}
    
    if os.path.exists(severity_file):
        df_sev = pd.read_csv(severity_file)
        info['total_images'] = len(df_sev)
        info['severity_dist'] = df_sev['severity'].value_counts().to_dict()
        info['crop_dist'] = df_sev['crop'].value_counts().to_dict()
        info['disease_dist'] = df_sev['disease'].value_counts().to_dict()
    
    if os.path.exists(features_file):
        df_feat = pd.read_csv(features_file)
        info['n_features'] = len([c for c in df_feat.columns if 
                                  c.startswith('f1_') or c.startswith('f2_') or c.startswith('f3_')])
    
    return info


def create_markdown_report(df_baseline, df_temporal, dataset_info, output_file='report_phase2.md'):
    """Tạo báo cáo Markdown."""
    
    report = []
    report.append("# BÁO CÁO KẾT QUẢ PHASE 2 - NHÁNH 06")
    report.append("## Perception-Fusion Thời Gian (Severity-based)\n")
    report.append(f"**Ngày tạo:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Thông tin dataset
    if dataset_info:
        report.append("## 1. Thông tin Dataset\n")
        report.append(f"- **Tổng số ảnh:** {dataset_info.get('total_images', 'N/A')}")
        report.append(f"- **Số features:** {dataset_info.get('n_features', 'N/A')}")
        
        if 'severity_dist' in dataset_info:
            report.append("\n### Phân bố theo Severity:")
            for sev, count in sorted(dataset_info['severity_dist'].items()):
                sev_name = ['Healthy', 'Mild', 'Moderate', 'Severe'][int(sev)]
                report.append(f"- **Severity {sev} ({sev_name}):** {count} ảnh")
        
        if 'crop_dist' in dataset_info:
            report.append("\n### Phân bố theo Crop:")
            for crop, count in dataset_info['crop_dist'].items():
                report.append(f"- **{crop}:** {count} ảnh")
    
    # Kết quả baseline
    if df_baseline is not None and len(df_baseline) > 0:
        report.append("\n## 2. Kết quả Baseline Models\n")
        
        # Classification
        df_class = df_baseline[df_baseline['model_type'] == 'classification']
        if len(df_class) > 0:
            report.append("### 2.1. Model 1A - Severity Classification\n")
            report.append("| Feature Set | Algorithm | N Features | Accuracy | F1 Macro | F1 Weighted |")
            report.append("|------------|-----------|------------|----------|----------|-------------|")
            
            for _, row in df_class.iterrows():
                report.append(
                    f"| {row['feature_set'].upper()} | {row['algorithm'].upper()} | "
                    f"{int(row['n_features'])} | {row.get('test_accuracy', 0):.4f} | "
                    f"{row.get('test_f1_macro', 0):.4f} | {row.get('test_f1_weighted', 0):.4f} |"
                )
        
        # Regression
        df_reg = df_baseline[df_baseline['model_type'] == 'regression']
        if len(df_reg) > 0:
            report.append("\n### 2.2. Model 1B - Severity Regression\n")
            report.append("| Feature Set | Algorithm | N Features | MAE | RMSE | R² |")
            report.append("|------------|-----------|------------|-----|------|----|")
            
            for _, row in df_reg.iterrows():
                report.append(
                    f"| {row['feature_set'].upper()} | {row['algorithm'].upper()} | "
                    f"{int(row['n_features'])} | {row.get('test_mae', 0):.4f} | "
                    f"{row.get('test_rmse', 0):.4f} | {row.get('test_r2', 0):.4f} |"
                )
        
        # Model tốt nhất
        if len(df_class) > 0:
            best_class = df_class.loc[df_class['test_accuracy'].idxmax()]
            report.append("\n### 2.3. Model Classification Tốt Nhất\n")
            report.append(f"- **Algorithm:** {best_class['algorithm'].upper()}")
            report.append(f"- **Feature Set:** {best_class['feature_set'].upper()}")
            report.append(f"- **Accuracy:** {best_class.get('test_accuracy', 0):.4f}")
            report.append(f"- **F1-macro:** {best_class.get('test_f1_macro', 0):.4f}")
    
    # Kết quả temporal
    if df_temporal is not None and len(df_temporal) > 0:
        report.append("\n## 3. Kết quả Temporal Models (2A)\n")
        report.append("| Feature Set | Algorithm | Time Method | Accuracy | F1 Macro | F1 Weighted |")
        report.append("|------------|-----------|-------------|----------|----------|-------------|")
        
        for _, row in df_temporal.iterrows():
            report.append(
                f"| {row['feature_set'].upper()} | {row['algorithm'].upper()} | "
                f"{row.get('time_method', 'N/A')} | {row.get('test_accuracy', 0):.4f} | "
                f"{row.get('test_f1_macro', 0):.4f} | {row.get('test_f1_weighted', 0):.4f} |"
            )
        
        if len(df_temporal) > 0:
            best_temp = df_temporal.loc[df_temporal['test_accuracy'].idxmax()]
            report.append("\n### 3.1. Model Temporal Tốt Nhất\n")
            report.append(f"- **Algorithm:** {best_temp['algorithm'].upper()}")
            report.append(f"- **Feature Set:** {best_temp['feature_set'].upper()}")
            report.append(f"- **Accuracy:** {best_temp.get('test_accuracy', 0):.4f}")
            report.append(f"- **F1-macro:** {best_temp.get('test_f1_macro', 0):.4f}")
    
    # So sánh Baseline vs Temporal
    if df_baseline is not None and df_temporal is not None:
        report.append("\n## 4. So sánh Baseline vs Temporal\n")
        
        # So sánh F4 models
        df_baseline_f4 = df_baseline[
            (df_baseline['model_type'] == 'classification') &
            (df_baseline['feature_set'] == 'f4')
        ]
        df_temp_f4 = df_temporal[df_temporal['feature_set'] == 'f4']
        
        if len(df_baseline_f4) > 0 and len(df_temp_f4) > 0:
            report.append("### 4.1. So sánh F4 Models\n")
            report.append("| Algorithm | Baseline Accuracy | Temporal Accuracy | Improvement |")
            report.append("|-----------|-------------------|-------------------|-------------|")
            
            for algo in ['svm', 'rf', 'mlp']:
                baseline = df_baseline_f4[df_baseline_f4['algorithm'] == algo]
                temporal = df_temp_f4[df_temp_f4['algorithm'] == algo]
                
                if len(baseline) > 0 and len(temporal) > 0:
                    base_acc = baseline.iloc[0].get('test_accuracy', 0)
                    temp_acc = temporal.iloc[0].get('test_accuracy', 0)
                    improvement = temp_acc - base_acc
                    report.append(
                        f"| {algo.upper()} | {base_acc:.4f} | {temp_acc:.4f} | "
                        f"{improvement:+.4f} ({improvement*100:+.2f}%) |"
                    )
    
    # Kết luận
    report.append("\n## 5. Kết luận\n")
    
    if df_baseline is not None and len(df_baseline) > 0:
        df_class = df_baseline[df_baseline['model_type'] == 'classification']
        if len(df_class) > 0:
            best = df_class.loc[df_class['test_accuracy'].idxmax()]
            report.append(f"Pipeline đã được thực hiện thành công với dataset gồm {dataset_info.get('total_images', 'N/A')} ảnh.")
            report.append(f"\nModel tốt nhất (Baseline):")
            report.append(f"- **Algorithm:** {best['algorithm'].upper()}")
            report.append(f"- **Feature Set:** {best['feature_set'].upper()}")
            report.append(f"- **Accuracy:** {best.get('test_accuracy', 0)*100:.2f}%")
            report.append(f"- **F1-macro:** {best.get('test_f1_macro', 0):.4f}")
    
    if df_temporal is not None and len(df_temporal) > 0:
        best_temp = df_temporal.loc[df_temporal['test_accuracy'].idxmax()]
        report.append(f"\nModel tốt nhất (Temporal):")
        report.append(f"- **Algorithm:** {best_temp['algorithm'].upper()}")
        report.append(f"- **Feature Set:** {best_temp['feature_set'].upper()}")
        report.append(f"- **Accuracy:** {best_temp.get('test_accuracy', 0)*100:.2f}%")
        report.append(f"- **F1-macro:** {best_temp.get('test_f1_macro', 0):.4f}")
    
    report.append("\n---\n")
    report.append("*Report được tạo tự động bởi pipeline Phase 2*")
    
    # Lưu file
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print(f"Da luu report vao: {output_file}")
    return output_file


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Tao bao cao Phase 2')
    parser.add_argument('--baseline', type=str, default='results/baseline_results.csv',
                       help='File CSV ket qua baseline')
    parser.add_argument('--temporal', type=str, default='results/temporal_results.csv',
                       help='File CSV ket qua temporal')
    parser.add_argument('--severity', type=str, default='data/severity_labels.csv',
                       help='File CSV severity labels')
    parser.add_argument('--features', type=str, default='data/leaf_features_with_severity.csv',
                       help='File CSV features')
    parser.add_argument('--output', type=str, default='report_phase2.md',
                       help='File output')
    
    args = parser.parse_args()
    
    # Load data
    df_baseline, df_temporal = load_results(args.baseline, args.temporal)
    dataset_info = load_dataset_info(args.severity, args.features)
    
    # Tạo report
    create_markdown_report(df_baseline, df_temporal, dataset_info, args.output)


if __name__ == '__main__':
    main()
