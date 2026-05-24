"""
Script 05: Train temporal-lite models (Model 2A/2B)
Model 2A: Severity + Time Index as Feature
Model 2B: Sequence Modeling (LSTM) - optional
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import joblib

# Import các hàm từ script 04
def get_feature_columns(df, feature_set='f4'):
    """Lấy tên các cột feature tương ứng với feature_set."""
    if feature_set == 'f1':
        return [col for col in df.columns if col.startswith('f1_')]
    elif feature_set == 'f2':
        return [col for col in df.columns if col.startswith('f1_') or col.startswith('f2_')]
    elif feature_set == 'f3':
        return [col for col in df.columns if col.startswith('f1_') or col.startswith('f3_')]
    elif feature_set == 'f4':
        return [col for col in df.columns if col.startswith('f1_') or 
                col.startswith('f2_') or col.startswith('f3_')]
    else:
        raise ValueError(f"Feature set khong hop le: {feature_set}")

def prepare_data(df_features, feature_set='f4', split='train'):
    """Chuẩn bị dữ liệu X, y từ DataFrame features."""
    if split != 'all':
        df = df_features[df_features['split'] == split].copy()
    else:
        df = df_features.copy()
    
    feature_cols = get_feature_columns(df, feature_set)
    
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Thieu columns: {missing_cols[:5]}...")
    
    X = df[feature_cols].values
    y_severity = df['severity'].values
    y_ratio = df['severity_ratio'].values
    
    return X, y_severity, y_ratio


def create_time_index(df, method='severity'):
    """
    Tạo time_index từ severity.
    
    Args:
        df: DataFrame với cột 'severity' và 'severity_ratio'
        method: 'severity' (dùng severity level) hoặc 'ratio' (dùng severity_ratio)
    
    Returns:
        time_index array
    """
    if method == 'severity':
        # time_index = severity (0,1,2,3)
        return df['severity'].values
    elif method == 'ratio':
        # time_index = normalized severity_ratio
        return df['severity_ratio'].values
    else:
        raise ValueError(f"Method khong hop le: {method}")


def train_temporal_model_2a(X_train, y_train, X_val, y_val,
                            time_index_train, time_index_val,
                            model_type='rf', feature_set_name='f4'):
    """
    Model 2A: Thêm time_index như một feature bổ sung.
    """
    print(f"\nTraining Model 2A - Temporal: {model_type.upper()} + {feature_set_name.upper()} + time_index")
    print(f"Train size: {len(X_train)}, Val size: {len(X_val)}")
    
    # Concatenate time_index to features
    X_train_time = np.column_stack([X_train, time_index_train])
    X_val_time = np.column_stack([X_val, time_index_val])
    
    # Scale features (không scale time_index)
    scaler = StandardScaler()
    # Chỉ scale phần feature, không scale time_index
    X_train_scaled = np.column_stack([
        scaler.fit_transform(X_train),
        time_index_train
    ])
    X_val_scaled = np.column_stack([
        scaler.transform(X_val),
        time_index_val
    ])
    
    if model_type == 'svm':
        model = SVC(kernel='rbf', C=10, gamma='scale', random_state=42, probability=True)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_val_scaled)
        X_train_use = X_train_scaled
        X_val_use = X_val_scaled
    
    elif model_type == 'rf':
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train_time, y_train)
        y_pred = model.predict(X_val_time)
        X_train_use = X_train_time
        X_val_use = X_val_time
    
    elif model_type == 'mlp':
        model = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation='relu',
            max_iter=200,
            random_state=42
        )
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_val_scaled)
        X_train_use = X_train_scaled
        X_val_use = X_val_scaled
    
    else:
        raise ValueError(f"Model type khong hop le: {model_type}")
    
    # Evaluate
    accuracy = accuracy_score(y_val, y_pred)
    f1_macro = f1_score(y_val, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_val, y_pred, average='weighted', zero_division=0)
    
    print(f"Val Accuracy: {accuracy:.4f}, F1-macro: {f1_macro:.4f}, F1-weighted: {f1_weighted:.4f}")
    
    return model, scaler if model_type != 'rf' else None


def train_all_temporal_models(features_file='data/leaf_features_with_severity.csv',
                              feature_sets=['f4'],
                              model_types=['svm', 'rf', 'mlp'],
                              time_method='severity'):
    """
    Train tất cả temporal models (2A).
    """
    # Đọc features
    df_features = pd.read_csv(features_file)
    
    # Chia train/val/test (giống script 04)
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
    
    print(f"\n{'='*70}")
    print("TRAIN TEMPORAL MODELS (2A)")
    print(f"{'='*70}")
    print(f"Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")
    
    results = []
    
    for feature_set in feature_sets:
        for model_type in model_types:
            try:
                print(f"\n{'#'*70}")
                print(f"Model 2A: {model_type.upper()} + {feature_set.upper()} + time_index")
                print(f"{'#'*70}")
                
                X_train, y_train_sev, _ = prepare_data(df_train, feature_set, 'all')
                
                # Sử dụng val nếu có
                if len(df_val) > 0:
                    X_val, y_val_sev, _ = prepare_data(df_val, feature_set, 'all')
                else:
                    X_test_temp, y_test_sev_temp, _ = prepare_data(df_test, feature_set, 'all')
                    X_val, y_val_sev = X_test_temp, y_test_sev_temp
                
                X_test, y_test_sev, _ = prepare_data(df_test, feature_set, 'all')
                
                # Tạo time_index
                time_index_train = create_time_index(df_train, method=time_method)
                time_index_val = create_time_index(df_val, method=time_method)
                time_index_test = create_time_index(df_test, method=time_method)
                
                # Train
                model, scaler = train_temporal_model_2a(
                    X_train, y_train_sev, X_val, y_val_sev,
                    time_index_train, time_index_val,
                    model_type, feature_set
                )
                
                # Evaluate on test (chỉ nếu có test samples)
                if len(X_test) == 0:
                    print("Warning: Test set rong, bo qua evaluation")
                    continue
                
                if model_type == 'rf':
                    X_test_time = np.column_stack([X_test, time_index_test])
                    y_test_pred = model.predict(X_test_time)
                else:
                    X_test_scaled = np.column_stack([
                        scaler.transform(X_test),
                        time_index_test
                    ])
                    y_test_pred = model.predict(X_test_scaled)
                
                test_acc = accuracy_score(y_test_sev, y_test_pred)
                test_f1_macro = f1_score(y_test_sev, y_test_pred, average='macro', zero_division=0)
                test_f1_weighted = f1_score(y_test_sev, y_test_pred, average='weighted', zero_division=0)
                
                # Lưu model
                model_path = f"models/{model_type}_f{feature_set[-1]}_temporal_{time_method}.pkl"
                os.makedirs(os.path.dirname(model_path), exist_ok=True)
                joblib.dump(model, model_path)
                if scaler:
                    scaler_path = f"models/{model_type}_f{feature_set[-1]}_temporal_{time_method}_scaler.pkl"
                    joblib.dump(scaler, scaler_path)
                
                results.append({
                    'model_type': 'temporal_2a',
                    'algorithm': model_type,
                    'feature_set': feature_set,
                    'time_method': time_method,
                    'n_features': X_train.shape[1] + 1,  # +1 for time_index
                    'test_accuracy': test_acc,
                    'test_f1_macro': test_f1_macro,
                    'test_f1_weighted': test_f1_weighted,
                    'model_path': model_path
                })
                
            except Exception as e:
                print(f"Error: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    # Lưu kết quả
    df_results = pd.DataFrame(results)
    results_file = 'results/temporal_results.csv'
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    df_results.to_csv(results_file, index=False)
    
    print(f"\n{'='*70}")
    print("TONG KET KET QUA TEMPORAL")
    print(f"{'='*70}")
    print(df_results.to_string(index=False))
    print(f"\nDa luu ket qua vao: {results_file}")
    
    return df_results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Train temporal models')
    parser.add_argument('--features-file', type=str,
                       default='data/leaf_features_with_severity.csv',
                       help='File CSV chua features')
    parser.add_argument('--feature-sets', nargs='+',
                       choices=['f1', 'f2', 'f3', 'f4'],
                       default=['f4'],
                       help='Cac feature set de train')
    parser.add_argument('--models', nargs='+',
                       choices=['svm', 'rf', 'mlp'],
                       default=['svm', 'rf', 'mlp'],
                       help='Cac model de train')
    parser.add_argument('--time-method', type=str,
                       choices=['severity', 'ratio'],
                       default='severity',
                       help='Cach tao time_index')
    
    args = parser.parse_args()
    
    df_results = train_all_temporal_models(
        args.features_file,
        args.feature_sets,
        args.models,
        time_method=args.time_method
    )
