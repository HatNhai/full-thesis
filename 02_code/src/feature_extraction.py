"""
Module trích xuất feature cho Phase 2 (Nhánh 06)
Tái sử dụng pipeline Phase 1 với điều chỉnh cho severity prediction
"""

import numpy as np
import cv2
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.color import rgb2hsv


def read_image(image_path):
    """Đọc ảnh và convert sang RGB."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Khong the doc anh: {image_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb


def extract_color_features(img):
    """
    F1: Color features (12 features)
    - RGB mean & std: 6 features
    - HSV mean & std: 6 features
    """
    # RGB features
    mean_rgb = np.mean(img, axis=(0, 1))
    std_rgb = np.std(img, axis=(0, 1))
    
    # HSV features
    img_hsv = rgb2hsv(img)
    mean_hsv = np.mean(img_hsv, axis=(0, 1))
    std_hsv = np.std(img_hsv, axis=(0, 1))
    
    # Kết hợp
    f1_features = np.concatenate([mean_rgb, std_rgb, mean_hsv, std_hsv])
    
    return {
        'f1_features': f1_features,
        'f1_names': [
            'R_mean', 'G_mean', 'B_mean', 'R_std', 'G_std', 'B_std',
            'H_mean', 'S_mean', 'V_mean', 'H_std', 'S_std', 'V_std'
        ]
    }


def extract_vegetation_indices(img):
    """
    F2: Vegetation-like indices (12 features)
    - VARI, Normalized Green, ExG
    - Statistics: mean, std, p10, p90 cho mỗi index
    """
    R = img[:, :, 0].astype(np.float32)
    G = img[:, :, 1].astype(np.float32)
    B = img[:, :, 2].astype(np.float32)
    epsilon = 1e-6
    
    # VARI
    vari = (G - R) / (G + R - B + epsilon)
    
    # Normalized Green
    total = R + G + B + epsilon
    norm_g = G / total
    
    # ExG (Excess Green)
    exg = 2 * G - R - B
    
    features = []
    feature_names = []
    
    for name, index in [('VARI', vari), ('NormG', norm_g), ('ExG', exg)]:
        features.extend([
            np.mean(index),
            np.std(index),
            np.percentile(index, 10),
            np.percentile(index, 90)
        ])
        feature_names.extend([
            f'{name}_mean', f'{name}_std', f'{name}_p10', f'{name}_p90'
        ])
    
    f2_features = np.array(features)
    
    return {
        'f2_features': f2_features,
        'f2_names': feature_names
    }


def extract_texture_features(img, reduce_levels=16):
    """
    F3: Texture features (75 features)
    - GLCM: 4 features (contrast, homogeneity, energy, correlation)
    - LBP histogram: 59 features
    """
    # Convert sang grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Giảm mức xám để GLCM ổn định
    gray_reduced = (gray // (256 // reduce_levels)).astype(np.uint8)
    
    # GLCM features
    distances = [1]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    
    glcm = graycomatrix(
        gray_reduced,
        distances=distances,
        angles=angles,
        levels=reduce_levels,
        symmetric=True,
        normed=True
    )
    
    # Tính các thuộc tính GLCM
    contrast = graycoprops(glcm, 'contrast').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    energy = graycoprops(glcm, 'energy').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    
    glcm_features = np.array([contrast, homogeneity, energy, correlation])
    glcm_names = ['GLCM_contrast', 'GLCM_homogeneity', 'GLCM_energy', 'GLCM_correlation']
    
    # LBP features
    P = 8
    R = 1
    lbp = local_binary_pattern(gray, P, R, method='uniform')
    
    # Histogram LBP
    n_bins = P * (P - 1) + 3  # 59 bins
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    
    # Kết hợp GLCM + LBP
    f3_features = np.concatenate([glcm_features, hist])
    f3_names = glcm_names + [f'LBP_bin_{i}' for i in range(n_bins)]
    
    return {
        'f3_features': f3_features,
        'f3_names': f3_names
    }


def extract_all_features(image_path, resize_size=None):
    """
    Trích xuất tất cả features (F1-F4) cho một ảnh.
    
    Returns:
        dict chứa f1_features, f2_features, f3_features, f4_features và feature_names
    """
    # Đọc ảnh
    img = read_image(image_path)
    
    # Resize nếu cần
    if resize_size is not None:
        img = cv2.resize(img, resize_size[::-1])
    
    # Extract các nhóm feature
    f1_dict = extract_color_features(img)
    f2_dict = extract_vegetation_indices(img)
    f3_dict = extract_texture_features(img)
    
    # Tổng hợp
    f1_features = f1_dict['f1_features']
    f2_features = f2_dict['f2_features']
    f3_features = f3_dict['f3_features']
    
    # F2 = F1 + Vegetation (theo plan.md: F2 có 12 features riêng, không bao gồm F1)
    # Nhưng để nhất quán với Phase 1, ta có thể tạo F2_full = F1 + F2
    f2_full = np.concatenate([f1_features, f2_features])
    
    # F3 = F1 + Texture
    f3_full = np.concatenate([f1_features, f3_features])
    
    # F4 = F1 + F2 + F3 (full)
    f4_features = np.concatenate([f1_features, f2_features, f3_features])
    
    # Tên feature
    f1_names = f1_dict['f1_names']
    f2_names = f1_names + f2_dict['f2_names']  # F2 bao gồm F1
    f3_names = f1_names + f3_dict['f3_names']  # F3 bao gồm F1
    f4_names = f1_names + f2_dict['f2_names'] + f3_dict['f3_names']
    
    return {
        'f1_features': f1_features,
        'f2_features': f2_full,
        'f3_features': f3_full,
        'f4_features': f4_features,
        'f1_names': f1_names,
        'f2_names': f2_names,
        'f3_names': f3_names,
        'f4_names': f4_names
    }
