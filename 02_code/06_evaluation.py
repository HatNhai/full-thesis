"""
Script 06: Đánh giá và visualization kết quả
- So sánh models
- Feature importance
- Confusion matrix
- t-SNE/UMAP visualization
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, classification_report
import joblib

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("Warning: umap-learn khong duoc cai dat. Se khong dung UMAP.")


def load_baseline_results(results_file='results/baseline_results.csv'):
    """Load kết quả baseline models."""
    if not os.path.exists(results_file):
        return None
    return pd.read_csv(results_file)


def load_temporal_results(results_file='results/temporal_results.csv'):
    """Load kết quả temporal models."""
    if not os.path.exists(results_file):
        return None
    return pd.read_csv(results_file)


def create_comparison_table(baseline_file='results/baseline_results.csv',
                           temporal_file='results/temporal_results.csv',
                           output_file='results/comparison_table.csv'):
    """
    Tạo bảng so sánh tổng hợp tất cả models.
    """
    df_baseline = load_baseline_results(baseline_file)
    df_temporal = load_temporal_results(temporal_file)
    
    comparison = []
    
    # Baseline classification
    if df_baseline is not None:
        df_class = df_baseline[df_baseline['model_type'] == 'classification']
        for _, row in df_class.iterrows():
            comparison.append({
                'Model Type': 'Baseline',
                'Feature Set': row['feature_set'].upper(),
                'Algorithm': row['algorithm'].upper(),
                'Time-aware': 'No',
                'Accuracy': row.get('test_accuracy', np.nan),
                'F1 Macro': row.get('test_f1_macro', np.nan),
                'MAE': np.nan,
                'RMSE': np.nan,
                'R²': np.nan
            })
        
        # Baseline regression
        df_reg = df_baseline[df_baseline['model_type'] == 'regression']
        for _, row in df_reg.iterrows():
            comparison.append({
                'Model Type': 'Baseline',
                'Feature Set': row['feature_set'].upper(),
                'Algorithm': row['algorithm'].upper(),
                'Time-aware': 'No',
                'Accuracy': np.nan,
                'F1 Macro': np.nan,
                'MAE': row.get('test_mae', np.nan),
                'RMSE': row.get('test_rmse', np.nan),
                'R²': row.get('test_r2', np.nan)
            })
    
    # Temporal models
    if df_temporal is not None:
        for _, row in df_temporal.iterrows():
            comparison.append({
                'Model Type': 'Temporal (2A)',
                'Feature Set': row['feature_set'].upper(),
                'Algorithm': row['algorithm'].upper(),
                'Time-aware': 'Yes',
                'Accuracy': row.get('test_accuracy', np.nan),
                'F1 Macro': row.get('test_f1_macro', np.nan),
                'MAE': np.nan,
                'RMSE': np.nan,
                'R²': np.nan
            })
    
    df_comparison = pd.DataFrame(comparison)
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df_comparison.to_csv(output_file, index=False)
    
    print(f"\n{'='*70}")
    print("BANG SO SANH TONG HOP")
    print(f"{'='*70}")
    print(df_comparison.to_string(index=False))
    print(f"\nDa luu vao: {output_file}")
    
    return df_comparison


def plot_confusion_matrix_for_best_model(features_file='data/leaf_features_with_severity.csv',
                                        results_file='results/baseline_results.csv',
                                        output_dir='results/confusion_matrices'):
    """
    Vẽ confusion matrix cho model tốt nhất.
    """
    df_results = load_baseline_results(results_file)
    if df_results is None:
        print("Khong tim thay ket qua baseline")
        return
    
    # Tìm model tốt nhất (theo accuracy)
    df_class = df_results[df_results['model_type'] == 'classification']
    if len(df_class) == 0:
        print("Khong tim thay classification model")
        return
    
    best_idx = df_class['test_accuracy'].idxmax()
    best = df_class.loc[best_idx]
    
    print(f"\nModel tot nhat: {best['algorithm'].upper()} + {best['feature_set'].upper()}")
    print(f"Accuracy: {best['test_accuracy']:.4f}")
    
    # Load model
    model_path = best['model_path']
    model = joblib.load(model_path)
    
    # Load data
    df_features = pd.read_csv(features_file)
    from sklearn.model_selection import train_test_split
    
    df_train = df_features[df_features['split'] == 'train'].copy()
    df_val = df_features[df_features['split'] == 'val'].copy()
    
    # Tách test từ val
    stratify_col = df_val[['severity', 'crop', 'disease']].apply(
        lambda x: f"{x['severity']}_{x['crop']}_{x['disease']}", axis=1
    )
    
    if len(df_val) < 10:
        df_test = df_val.copy()
        df_val = pd.DataFrame()
    else:
        min_samples = stratify_col.value_counts().min()
        if min_samples < 2:
            df_val, df_test = train_test_split(
                df_val, test_size=0.2, random_state=42
            )
        else:
            df_val, df_test = train_test_split(
                df_val, test_size=0.2, random_state=42,
                stratify=stratify_col
            )
    
    # Prepare test data - use same feature set as best model
    fs = best['feature_set']
    if fs == 'f1':
        feature_cols = [c for c in df_test.columns if c.startswith('f1_')]
    elif fs == 'f2':
        feature_cols = [c for c in df_test.columns if c.startswith('f1_') or c.startswith('f2_')]
    elif fs == 'f3':
        feature_cols = [c for c in df_test.columns if c.startswith('f1_') or c.startswith('f3_')]
    else:
        feature_cols = [c for c in df_test.columns if c.startswith('f1_') or c.startswith('f2_') or c.startswith('f3_')]
    X_test = df_test[feature_cols].values
    y_test = df_test['severity'].values
    
    # Predict
    if best['algorithm'] == 'rf':
        y_pred = model.predict(X_test)
    else:
        scaler_path = model_path.replace('_classification.pkl', '_scaler.pkl')
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            X_test_scaled = scaler.transform(X_test)
            y_pred = model.predict(X_test_scaled)
        else:
            print(f"Warning: Khong tim thay scaler {scaler_path}")
            return
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['0 (Healthy)', '1 (Mild)', '2 (Moderate)', '3 (Severe)'],
                yticklabels=['0 (Healthy)', '1 (Mild)', '2 (Moderate)', '3 (Severe)'])
    plt.title(f"Confusion Matrix - {best['algorithm'].upper()} + {best['feature_set'].upper()}")
    plt.ylabel('True Severity')
    plt.xlabel('Predicted Severity')
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"cm_{best['algorithm']}_{best['feature_set']}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Da luu confusion matrix vao: {output_path}")
    plt.close()


def plot_feature_importance(features_file='data/leaf_features_with_severity.csv',
                           results_file='results/baseline_results.csv',
                           output_file='results/feature_importance.png'):
    """
    Vẽ feature importance từ Random Forest model tốt nhất.
    """
    df_results = load_baseline_results(results_file)
    if df_results is None:
        return
    
    # Tìm RF model tốt nhất
    df_rf = df_results[
        (df_results['model_type'] == 'classification') &
        (df_results['algorithm'] == 'rf')
    ]
    
    if len(df_rf) == 0:
        print("Khong tim thay RF model")
        return
    
    best_idx = df_rf['test_accuracy'].idxmax()
    best = df_rf.loc[best_idx]
    
    # Load model
    model = joblib.load(best['model_path'])
    
    # Get feature names - use same feature set as model
    df_features = pd.read_csv(features_file)
    fs = best['feature_set']
    if fs == 'f1':
        feature_cols = [c for c in df_features.columns if c.startswith('f1_')]
    elif fs == 'f2':
        feature_cols = [c for c in df_features.columns if c.startswith('f1_') or c.startswith('f2_')]
    elif fs == 'f3':
        feature_cols = [c for c in df_features.columns if c.startswith('f1_') or c.startswith('f3_')]
    else:
        feature_cols = [c for c in df_features.columns if c.startswith('f1_') or c.startswith('f2_') or c.startswith('f3_')]
    
    # Feature importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:20]  # Top 20
    
    # Plot
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [feature_cols[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title(f"Top 20 Feature Importance - RF + {best['feature_set'].upper()}")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Da luu feature importance vao: {output_file}")
    plt.close()


def plot_tsne_severity(features_file='data/leaf_features_with_severity.csv',
                      feature_set='f4',
                      output_file='results/tsne_severity.png',
                      n_samples=2000):
    """
    Vẽ t-SNE của feature space, màu theo severity level.
    """
    df_features = pd.read_csv(features_file)
    
    # Sample nếu cần
    if len(df_features) > n_samples:
        df_features = df_features.sample(n_samples, random_state=42)
    
    # Get features
    feature_cols = [col for col in df_features.columns if 
                   col.startswith('f1_') or col.startswith('f2_') or col.startswith('f3_')]
    X = df_features[feature_cols].values
    y = df_features['severity'].values
    
    # t-SNE
    print(f"\nDang tinh t-SNE cho {len(X)} mau...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X)
    
    # Plot
    plt.figure(figsize=(10, 8))
    severity_labels = ['0 (Healthy)', '1 (Mild)', '2 (Moderate)', '3 (Severe)']
    colors = ['green', 'yellow', 'orange', 'red']
    
    for severity in [0, 1, 2, 3]:
        mask = y == severity
        plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                   label=severity_labels[severity], c=colors[severity],
                   alpha=0.6, s=50)
    
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.title(f't-SNE Feature Space - {feature_set.upper()} (colored by Severity)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Da luu t-SNE visualization vao: {output_file}")
    plt.close()


def plot_severity_distribution(severity_file='data/severity_labels.csv',
                               output_file='results/severity_distribution.png'):
    """
    Vẽ histogram phân bố severity theo crop/disease.
    """
    df_severity = pd.read_csv(severity_file)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Phân bố theo crop
    df_severity.groupby(['crop', 'severity']).size().unstack().plot(
        kind='bar', ax=axes[0], rot=0
    )
    axes[0].set_title('Severity Distribution by Crop')
    axes[0].set_xlabel('Crop')
    axes[0].set_ylabel('Count')
    axes[0].legend(['0 (Healthy)', '1 (Mild)', '2 (Moderate)', '3 (Severe)'])
    
    # Phân bố theo disease
    df_severity.groupby(['disease', 'severity']).size().unstack().plot(
        kind='bar', ax=axes[1], rot=45
    )
    axes[1].tick_params(axis='x', rotation=45)
    for label in axes[1].get_xticklabels():
        label.set_ha('right')
    axes[1].set_title('Severity Distribution by Disease')
    axes[1].set_xlabel('Disease')
    axes[1].set_ylabel('Count')
    axes[1].legend(['0 (Healthy)', '1 (Mild)', '2 (Moderate)', '3 (Severe)'])
    
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Da luu severity distribution vao: {output_file}")
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Danh gia va visualization')
    parser.add_argument('--features-file', type=str,
                       default='data/leaf_features_with_severity.csv',
                       help='File CSV chua features')
    parser.add_argument('--severity-file', type=str,
                       default='data/severity_labels.csv',
                       help='File CSV chua severity labels')
    parser.add_argument('--baseline-results', type=str,
                       default='results/baseline_results.csv',
                       help='File CSV ket qua baseline')
    parser.add_argument('--temporal-results', type=str,
                       default='results/temporal_results.csv',
                       help='File CSV ket qua temporal')
    parser.add_argument('--plot', type=str, nargs='+',
                       choices=['comparison', 'confusion', 'importance', 'tsne', 'distribution', 'all'],
                       default='all',
                       help='Cac plot can ve')
    
    args = parser.parse_args()
    
    plots = args.plot if isinstance(args.plot, list) else [args.plot]
    if 'all' in plots:
        plots = ['comparison', 'confusion', 'importance', 'tsne', 'distribution']
    
    if 'comparison' in plots:
        create_comparison_table(args.baseline_results, args.temporal_results)
    
    if 'confusion' in plots:
        plot_confusion_matrix_for_best_model(args.features_file, args.baseline_results)
    
    if 'importance' in plots:
        plot_feature_importance(args.features_file, args.baseline_results)
    
    if 'tsne' in plots:
        plot_tsne_severity(args.features_file, feature_set='f4')
    
    if 'distribution' in plots:
        plot_severity_distribution(args.severity_file)
    
    print("\nHoan thanh evaluation va visualization!")


if __name__ == '__main__':
    main()
