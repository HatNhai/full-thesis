"""
Script tạo báo cáo cuối cùng chi tiết cho Phase 2
Chuẩn bị cho đồ án tốt nghiệp
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path


def analyze_results():
    """Phân tích kết quả chi tiết."""
    results = {}
    
    # Load baseline results
    if os.path.exists('results/baseline_results.csv'):
        df_baseline = pd.read_csv('results/baseline_results.csv')
        results['baseline'] = df_baseline
    
    # Load temporal results
    if os.path.exists('results/temporal_results.csv'):
        df_temporal = pd.read_csv('results/temporal_results.csv')
        results['temporal'] = df_temporal
    
    # Load dataset info
    if os.path.exists('data/severity_labels.csv'):
        df_sev = pd.read_csv('data/severity_labels.csv')
        results['dataset'] = {
            'total': len(df_sev),
            'severity_dist': df_sev['severity'].value_counts().to_dict(),
            'crop_dist': df_sev['crop'].value_counts().to_dict(),
            'disease_dist': df_sev['disease'].value_counts().to_dict()
        }
    
    return results


def create_final_report(results, output_file='FINAL_REPORT_PHASE2.md'):
    """Tạo báo cáo cuối cùng chi tiết."""
    
    report = []
    report.append("# BÁO CÁO CUỐI CÙNG - PHASE 2")
    report.append("## Nhánh 06: Perception-Fusion Thời Gian (Severity-based)")
    report.append("")
    report.append(f"**Ngày tạo:** {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    report.append(f"**Sinh viên:** Vũ Thị Thanh Nhài")
    report.append(f"**Mã sinh viên:** 2251162093")
    report.append("")
    
    # 1. Tổng quan
    report.append("## 1. TỔNG QUAN DỰ ÁN")
    report.append("")
    report.append("### 1.1. Mục tiêu")
    report.append("- Xây dựng mô hình Perception có yếu tố thời gian (temporal-lite)")
    report.append("- Dự đoán mức độ bệnh (severity) trên lá cây")
    report.append("- Phục vụ perception/state cho DRL anomaly-aware")
    report.append("")
    
    report.append("### 1.2. Dataset")
    if 'dataset' in results:
        ds = results['dataset']
        report.append(f"- **Tổng số ảnh:** {ds['total']:,} ảnh")
        report.append(f"- **Cây trồng:** Tomato ({ds['crop_dist'].get('Tomato', 0):,} ảnh), Potato ({ds['crop_dist'].get('Potato', 0):,} ảnh)")
        report.append("")
        report.append("**Phân bố theo Severity:**")
        severity_names = {0: 'Healthy', 1: 'Mild', 2: 'Moderate', 3: 'Severe'}
        for sev, count in sorted(ds['severity_dist'].items()):
            pct = count / ds['total'] * 100
            report.append(f"- Severity {sev} ({severity_names[int(sev)]}): {count:,} ảnh ({pct:.2f}%)")
    report.append("")
    
    # 2. Phương pháp
    report.append("## 2. PHƯƠNG PHÁP")
    report.append("")
    report.append("### 2.1. Feature Extraction")
    report.append("- **F1 (Color):** 12 features - RGB + HSV mean & std")
    report.append("- **F2 (Color + Vegetation):** 24 features - F1 + VARI, NormG, ExG")
    report.append("- **F3 (Color + Texture):** 75 features - F1 + GLCM + LBP")
    report.append("- **F4 (Full):** 87 features - F1 + F2 + F3")
    report.append("")
    
    report.append("### 2.2. Models")
    report.append("**Model 1A - Severity Classification (4 classes):**")
    report.append("- SVM (RBF kernel)")
    report.append("- Random Forest (300 trees)")
    report.append("- MLP (128-64 hidden layers)")
    report.append("")
    report.append("**Model 1B - Severity Regression:**")
    report.append("- Ridge Regression")
    report.append("- Random Forest Regressor")
    report.append("- MLP Regressor")
    report.append("")
    report.append("**Model 2A - Temporal (với time_index):**")
    report.append("- Thêm time_index như feature bổ sung")
    report.append("- time_index = severity level hoặc severity_ratio")
    report.append("")
    
    # 3. Kết quả
    report.append("## 3. KẾT QUẢ THỰC NGHIỆM")
    report.append("")
    
    if 'baseline' in results:
        df_baseline = results['baseline']
        
        # Classification results
        df_class = df_baseline[df_baseline['model_type'] == 'classification']
        if len(df_class) > 0:
            report.append("### 3.1. Kết quả Classification (Model 1A)")
            report.append("")
            report.append("| Feature Set | Algorithm | Accuracy | F1 Macro | F1 Weighted |")
            report.append("|------------|-----------|----------|----------|-------------|")
            
            for _, row in df_class.iterrows():
                report.append(
                    f"| {row['feature_set'].upper()} | {row['algorithm'].upper()} | "
                    f"{row['test_accuracy']:.4f} | {row['test_f1_macro']:.4f} | "
                    f"{row['test_f1_weighted']:.4f} |"
                )
            
            # Best model
            best_class = df_class.loc[df_class['test_accuracy'].idxmax()]
            report.append("")
            report.append(f"**Model tốt nhất:** {best_class['algorithm'].upper()} + {best_class['feature_set'].upper()}")
            report.append(f"- Accuracy: **{best_class['test_accuracy']*100:.2f}%**")
            report.append(f"- F1-macro: **{best_class['test_f1_macro']:.4f}**")
            report.append(f"- F1-weighted: **{best_class['test_f1_weighted']:.4f}**")
            report.append("")
        
        # Regression results
        df_reg = df_baseline[df_baseline['model_type'] == 'regression']
        if len(df_reg) > 0:
            report.append("### 3.2. Kết quả Regression (Model 1B)")
            report.append("")
            report.append("| Feature Set | Algorithm | MAE | RMSE | R² |")
            report.append("|------------|-----------|-----|------|----|")
            
            for _, row in df_reg.iterrows():
                report.append(
                    f"| {row['feature_set'].upper()} | {row['algorithm'].upper()} | "
                    f"{row['test_mae']:.4f} | {row['test_rmse']:.4f} | {row['test_r2']:.4f} |"
                )
            
            # Best model
            best_reg = df_reg.loc[df_reg['test_r2'].idxmax()]
            report.append("")
            report.append(f"**Model tốt nhất:** {best_reg['algorithm'].upper()} + {best_reg['feature_set'].upper()}")
            report.append(f"- MAE: **{best_reg['test_mae']:.4f}**")
            report.append(f"- RMSE: **{best_reg['test_rmse']:.4f}**")
            report.append(f"- R²: **{best_reg['test_r2']:.4f}**")
            report.append("")
    
    # Temporal results
    if 'temporal' in results:
        df_temporal = results['temporal']
        report.append("### 3.3. Kết quả Temporal Models (Model 2A)")
        report.append("")
        report.append("| Feature Set | Algorithm | Time Method | Accuracy | F1 Macro |")
        report.append("|------------|-----------|-------------|----------|----------|")
        
        for _, row in df_temporal.iterrows():
            report.append(
                f"| {row['feature_set'].upper()} | {row['algorithm'].upper()} | "
                f"{row.get('time_method', 'N/A')} | {row['test_accuracy']:.4f} | "
                f"{row['test_f1_macro']:.4f} |"
            )
        
        if len(df_temporal) > 0:
            best_temp = df_temporal.loc[df_temporal['test_accuracy'].idxmax()]
            report.append("")
            report.append(f"**Model tốt nhất:** {best_temp['algorithm'].upper()} + {best_temp['feature_set'].upper()}")
            report.append(f"- Accuracy: **{best_temp['test_accuracy']*100:.2f}%**")
            report.append("")
    
    # 4. Phân tích và thảo luận
    report.append("## 4. PHÂN TÍCH VÀ THẢO LUẬN")
    report.append("")
    
    if 'baseline' in results:
        df_baseline = results['baseline']
        df_class = df_baseline[df_baseline['model_type'] == 'classification']
        
        # So sánh feature sets
        report.append("### 4.1. So sánh các bộ Feature")
        report.append("")
        feature_performance = df_class.groupby('feature_set')['test_accuracy'].mean().sort_values(ascending=False)
        for feat, acc in feature_performance.items():
            report.append(f"- **{feat.upper()}:** Accuracy trung bình = {acc:.4f} ({acc*100:.2f}%)")
        report.append("")
        
        # So sánh algorithms
        report.append("### 4.2. So sánh các thuật toán")
        report.append("")
        algo_performance = df_class.groupby('algorithm')['test_accuracy'].mean().sort_values(ascending=False)
        for algo, acc in algo_performance.items():
            report.append(f"- **{algo.upper()}:** Accuracy trung bình = {acc:.4f} ({acc*100:.2f}%)")
        report.append("")
    
    # 5. Kết luận
    report.append("## 5. KẾT LUẬN")
    report.append("")
    
    if 'baseline' in results:
        df_baseline = results['baseline']
        df_class = df_baseline[df_baseline['model_type'] == 'classification']
        best = df_class.loc[df_class['test_accuracy'].idxmax()]
        
        report.append("### 5.1. Kết quả chính")
        report.append(f"- Pipeline đã được thực hiện thành công với {results.get('dataset', {}).get('total', 0):,} ảnh")
        report.append(f"- Model classification tốt nhất đạt **{best['test_accuracy']*100:.2f}% accuracy**")
        report.append(f"- Feature set tốt nhất: **{best['feature_set'].upper()}**")
        report.append(f"- Algorithm tốt nhất: **{best['algorithm'].upper()}**")
        report.append("")
        
        report.append("### 5.2. Đóng góp")
        report.append("- Xây dựng pipeline hoàn chỉnh cho severity prediction")
        report.append("- So sánh hiệu quả của các bộ feature khác nhau")
        report.append("- Đánh giá hiệu năng của các thuật toán ML")
        report.append("- Tích hợp yếu tố thời gian (temporal) vào mô hình")
        report.append("")
        
        report.append("### 5.3. Hướng phát triển")
        report.append("- Mở rộng dataset với nhiều loại cây trồng hơn")
        report.append("- Thử nghiệm với deep learning models (CNN, ResNet)")
        report.append("- Cải thiện severity labeling bằng supervised learning")
        report.append("- Tích hợp vào hệ thống DRL anomaly-aware")
        report.append("")
    
    report.append("---")
    report.append("")
    report.append("*Báo cáo được tạo tự động từ kết quả thực nghiệm Phase 2*")
    
    # Lưu file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print(f"\nDa luu bao cao cuoi cung vao: {output_file}")
    return output_file


def create_package_structure():
    """Tạo cấu trúc package cho đồ án tốt nghiệp."""
    package_dir = Path('package_Phase2_DATN')
    package_dir.mkdir(exist_ok=True)
    
    # Cấu trúc thư mục
    dirs = [
        'code',
        'data/samples',
        'models/best_models',
        'results',
        'reports',
        'documentation'
    ]
    
    for d in dirs:
        (package_dir / d).mkdir(parents=True, exist_ok=True)
    
    print(f"\nDa tao cau truc package tai: {package_dir}")
    return package_dir


def copy_essential_files(package_dir):
    """Copy các file cần thiết vào package."""
    import shutil
    
    # Copy code
    code_files = [
        '01_data_filtering.py',
        '02_severity_labeling.py',
        '03_feature_extraction.py',
        '04_train_baseline.py',
        '05_train_temporal.py',
        '06_evaluation.py',
        'run_pipeline.py',
        'generate_report.py',
        'check_progress.py'
    ]
    
    for f in code_files:
        if os.path.exists(f):
            shutil.copy2(f, package_dir / 'code' / f)
    
    # Copy src
    if os.path.exists('src'):
        shutil.copytree('src', package_dir / 'code' / 'src', dirs_exist_ok=True)
    
    # Copy best models
    if os.path.exists('models'):
        best_models = [
            'mlp_f2_classification.pkl',
            'rf_f2_regression.pkl',
            'rf_f4_temporal_severity.pkl'
        ]
        for m in best_models:
            if os.path.exists(f'models/{m}'):
                shutil.copy2(f'models/{m}', package_dir / 'models' / 'best_models' / m)
    
    # Copy results
    if os.path.exists('results'):
        for f in ['baseline_results.csv', 'comparison_table.csv', 'temporal_results.csv']:
            if os.path.exists(f'results/{f}'):
                shutil.copy2(f'results/{f}', package_dir / 'results' / f)
    
    # Copy reports
    for f in ['report_phase2.md', 'FINAL_REPORT_PHASE2.md', 'REPORT_BASELINE_PHASE2.md', 'SUMMARY_REPORT.md']:
        if os.path.exists(f):
            shutil.copy2(f, package_dir / 'reports' / f)
    # Copy documentation
    for f in ['ARCHITECTURE.md', 'LUU_Y_PIPELINE.md', 'HUONG_DAN_DOC_PHASE2.md', 'README_DATN.md']:
        if os.path.exists(f):
            shutil.copy2(f, package_dir / 'documentation' / f)
    
    # Copy README
    if os.path.exists('README.md'):
        shutil.copy2('README.md', package_dir / 'README.md')
    
    print(f"Da copy cac file can thiet vao package")


def create_package_readme(package_dir):
    """Tạo README cho package."""
    readme = []
    readme.append("# PACKAGE PHASE 2 - NHÁNH 06")
    readme.append("## Perception-Fusion Thời Gian (Severity-based)")
    readme.append("")
    readme.append("### Thông tin")
    readme.append("- **Sinh viên:** Vũ Thị Thanh Nhài")
    readme.append("- **Mã sinh viên:** 2251162093")
    readme.append("- **Dataset:** New Plant Diseases Dataset (21,608 ảnh)")
    readme.append("")
    readme.append("### Cấu trúc")
    readme.append("")
    readme.append("```")
    readme.append("package_Phase2_DATN/")
    readme.append("├── code/              # Source code")
    readme.append("├── data/samples/      # Sample data")
    readme.append("├── models/best_models/ # Best trained models")
    readme.append("├── results/          # Experimental results")
    readme.append("├── reports/          # Reports and documentation")
    readme.append("└── documentation/    # Additional docs")
    readme.append("```")
    readme.append("")
    readme.append("### Kết quả chính")
    readme.append("- **Best Classification Model:** MLP + F2 - Accuracy: 99.34%")
    readme.append("- **Best Regression Model:** RF + F2 - R²: 0.983")
    readme.append("")
    readme.append("### Hướng dẫn sử dụng")
    readme.append("Xem file README.md trong thư mục gốc hoặc documentation/")
    readme.append("")
    
    with open(package_dir / 'README.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(readme))
    
    print(f"Da tao README cho package")


def main():
    """Main function."""
    print("\n" + "="*70)
    print("TAO BAO CAO CUOI CUNG VA CHUAN BI PACKAGE")
    print("="*70)
    
    # Phân tích kết quả
    print("\n1. Dang phan tich ket qua...")
    results = analyze_results()
    
    # Tạo báo cáo cuối cùng
    print("2. Dang tao bao cao cuoi cung...")
    create_final_report(results)
    
    # Tạo package
    print("3. Dang tao package cho do an tot nghiep...")
    package_dir = create_package_structure()
    copy_essential_files(package_dir)
    create_package_readme(package_dir)
    
    print("\n" + "="*70)
    print("HOAN THANH!")
    print("="*70)
    print(f"\nBao cao cuoi cung: FINAL_REPORT_PHASE2.md")
    print(f"Package da chuan bi: {package_dir}")
    print("\nCac file quan trong:")
    print("  - FINAL_REPORT_PHASE2.md: Bao cao chi tiet")
    print("  - package_Phase2_DATN/: Package cho do an")
    print("  - results/baseline_results.csv: Ket qua baseline")
    print("  - results/comparison_table.csv: Bang so sanh")


if __name__ == '__main__':
    main()
