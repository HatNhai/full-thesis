# BÁO CÁO CUỐI CÙNG - PHASE 2
## Nhánh 06: Perception-Fusion Thời Gian (Severity-based)

**Ngày tạo:** 19/03/2026 07:24:31
**Sinh viên:** Vũ Thị Thanh Nhài
**Mã sinh viên:** 2251162093

## 1. TỔNG QUAN DỰ ÁN

### 1.1. Mục tiêu
- Xây dựng mô hình Perception có yếu tố thời gian (temporal-lite)
- Dự đoán mức độ bệnh (severity) trên lá cây
- Phục vụ perception/state cho DRL anomaly-aware

### 1.2. Dataset
- **Tổng số ảnh:** 21,608 ảnh
- **Cây trồng:** Tomato (13,549 ảnh), Potato (8,059 ảnh)

**Phân bố theo Severity:**
- Severity 0 (Healthy): 5,510 ảnh (25.50%)
- Severity 1 (Mild): 465 ảnh (2.15%)
- Severity 2 (Moderate): 881 ảnh (4.08%)
- Severity 3 (Severe): 14,752 ảnh (68.27%)

## 2. PHƯƠNG PHÁP

### 2.0. Quy trình phát triển (Baseline mới → Temporal)

Phase 2 xây dựng **hoàn toàn trên dataset Tomato/Potato** (21,608 ảnh):

1. **Bước 04 — Baseline mới:** Train Model 1A (classification) và 1B (regression) chỉ từ feature ảnh F1–F4.
2. **Bước 05 — Temporal:** Phát triển TỪ baseline — thêm `time_index` (severity level) vào input. Model 2A = [F4] + [time_index] × RF.
3. **Kết quả:** Baseline RF+F4: 98.95% → Temporal RF+F4+time: **99.87%** (+0.92%).

→ Chi tiết: `PHAT_TRIEN_BASELINE_TEMPORAL.md`

### 2.1. Feature Extraction
- **F1 (Color):** 12 features - RGB + HSV mean & std
- **F2 (Color + Vegetation):** 24 features - F1 + VARI, NormG, ExG
- **F3 (Color + Texture):** 75 features - F1 + GLCM + LBP
- **F4 (Full):** 87 features - F1 + F2 + F3

### 2.2. Models
**Model 1A - Severity Classification (4 classes):**
- SVM (RBF kernel)
- Random Forest (300 trees)
- MLP (128-64 hidden layers)

**Model 1B - Severity Regression:**
- Ridge Regression
- Random Forest Regressor
- MLP Regressor

**Model 2A - Temporal (với time_index):**
- Thêm time_index như feature bổ sung
- time_index = severity level hoặc severity_ratio

## 3. KẾT QUẢ THỰC NGHIỆM

### 3.1. Kết quả Classification (Model 1A)

| Feature Set | Algorithm | Accuracy | F1 Macro | F1 Weighted |
|------------|-----------|----------|----------|-------------|
| F1 | SVM | 0.9777 | 0.9212 | 0.9774 |
| F1 | RF | 0.9882 | 0.9470 | 0.9880 |
| F1 | MLP | 0.9895 | 0.9394 | 0.9893 |
| F2 | SVM | 0.9829 | 0.9233 | 0.9829 |
| F2 | RF | 0.9869 | 0.9429 | 0.9867 |
| F2 | MLP | 0.9934 | 0.9661 | 0.9933 |
| F3 | SVM | 0.9829 | 0.9276 | 0.9826 |
| F3 | RF | 0.9869 | 0.9565 | 0.9866 |
| F3 | MLP | 0.9908 | 0.9367 | 0.9906 |
| F4 | SVM | 0.9869 | 0.9364 | 0.9869 |
| F4 | RF | 0.9895 | 0.9404 | 0.9893 |
| F4 | MLP | 0.9908 | 0.9453 | 0.9906 |

**Model tốt nhất:** MLP + F2
- Accuracy: **99.34%**
- F1-macro: **0.9661**
- F1-weighted: **0.9933**

### 3.2. Kết quả Regression (Model 1B)

| Feature Set | Algorithm | MAE | RMSE | R² |
|------------|-----------|-----|------|----|
| F1 | RIDGE | 0.0638 | 0.0967 | 0.6643 |
| F1 | RF | 0.0142 | 0.0263 | 0.9752 |
| F1 | MLP | 0.0182 | 0.0256 | 0.9765 |
| F2 | RIDGE | 0.0494 | 0.0775 | 0.7844 |
| F2 | RF | 0.0079 | 0.0217 | 0.9832 |
| F2 | MLP | 0.0198 | 0.0292 | 0.9695 |
| F3 | RIDGE | 0.0404 | 0.0577 | 0.8806 |
| F3 | RF | 0.0156 | 0.0323 | 0.9626 |
| F3 | MLP | 0.0238 | 0.0323 | 0.9626 |
| F4 | RIDGE | 0.0370 | 0.0535 | 0.8974 |
| F4 | RF | 0.0080 | 0.0200 | 0.9857 |
| F4 | MLP | 0.0183 | 0.0261 | 0.9755 |

**Model tốt nhất:** RF + F4
- MAE: **0.0080**
- RMSE: **0.0200**
- R²: **0.9857**

### 3.3. Kết quả Temporal Models (Model 2A)

| Feature Set | Algorithm | Time Method | Accuracy | F1 Macro |
|------------|-----------|-------------|----------|----------|
| F4 | RF | severity | 0.9987 | 0.9882 |

**Model tốt nhất:** RF + F4
- Accuracy: **99.87%**

## 4. PHÂN TÍCH VÀ THẢO LUẬN

### 4.1. So sánh các bộ Feature

- **F4:** Accuracy trung bình = 0.9891 (98.91%)
- **F2:** Accuracy trung bình = 0.9878 (98.78%)
- **F3:** Accuracy trung bình = 0.9869 (98.69%)
- **F1:** Accuracy trung bình = 0.9851 (98.51%)

### 4.2. So sánh các thuật toán

- **MLP:** Accuracy trung bình = 0.9911 (99.11%)
- **RF:** Accuracy trung bình = 0.9879 (98.79%)
- **SVM:** Accuracy trung bình = 0.9826 (98.26%)

## 5. KẾT LUẬN

### 5.1. Kết quả chính
- Pipeline đã được thực hiện thành công với 21,608 ảnh
- Model classification tốt nhất đạt **99.34% accuracy**
- Feature set tốt nhất: **F2**
- Algorithm tốt nhất: **MLP**

### 5.2. Đóng góp
- Xây dựng pipeline hoàn chỉnh cho severity prediction
- So sánh hiệu quả của các bộ feature khác nhau
- Đánh giá hiệu năng của các thuật toán ML
- Tích hợp yếu tố thời gian (temporal) vào mô hình

### 5.3. Hướng phát triển
- Mở rộng dataset với nhiều loại cây trồng hơn
- Thử nghiệm với deep learning models (CNN, ResNet)
- Cải thiện severity labeling bằng supervised learning
- Tích hợp vào hệ thống DRL anomaly-aware

---

*Báo cáo được tạo tự động từ kết quả thực nghiệm Phase 2*