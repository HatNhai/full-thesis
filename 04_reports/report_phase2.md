# BÁO CÁO KẾT QUẢ PHASE 2 - NHÁNH 06
## Perception-Fusion Thời Gian (Severity-based)

**Ngày tạo:** 2026-02-11 09:51:09

## 1. Thông tin Dataset

- **Tổng số ảnh:** 21608
- **Số features:** 87

### Phân bố theo Severity:
- **Severity 0 (Healthy):** 5510 ảnh
- **Severity 1 (Mild):** 465 ảnh
- **Severity 2 (Moderate):** 881 ảnh
- **Severity 3 (Severe):** 14752 ảnh

### Phân bố theo Crop:
- **Tomato:** 13549 ảnh
- **Potato:** 8059 ảnh

## 2. Kết quả Baseline Models

### 2.1. Model 1A - Severity Classification

| Feature Set | Algorithm | N Features | Accuracy | F1 Macro | F1 Weighted |
|------------|-----------|------------|----------|----------|-------------|
| F1 | SVM | 12 | 0.9714 | 0.9782 | 0.9708 |
| F1 | RF | 12 | 0.8857 | 0.6951 | 0.8575 |
| F1 | MLP | 12 | 0.9429 | 0.8803 | 0.9384 |
| F2 | SVM | 24 | 1.0000 | 1.0000 | 1.0000 |
| F2 | RF | 24 | 0.8857 | 0.6951 | 0.8575 |
| F2 | MLP | 24 | 0.9429 | 0.8900 | 0.9383 |
| F3 | SVM | 75 | 0.9714 | 0.9800 | 0.9720 |
| F3 | RF | 75 | 0.9429 | 0.7400 | 0.9154 |
| F3 | MLP | 75 | 0.9714 | 0.9116 | 0.9670 |
| F4 | SVM | 87 | 1.0000 | 1.0000 | 1.0000 |
| F4 | RF | 87 | 0.9429 | 0.7400 | 0.9154 |
| F4 | MLP | 87 | 0.9714 | 0.9116 | 0.9670 |

### 2.2. Model 1B - Severity Regression

| Feature Set | Algorithm | N Features | MAE | RMSE | R² |
|------------|-----------|------------|-----|------|----|
| F1 | RIDGE | 12 | 0.0599 | 0.1004 | 0.6336 |
| F1 | RF | 12 | 0.0449 | 0.0569 | 0.8823 |
| F1 | MLP | 12 | 0.0354 | 0.0475 | 0.9178 |
| F2 | RIDGE | 24 | 0.0352 | 0.0462 | 0.9224 |
| F2 | RF | 24 | 0.0328 | 0.0421 | 0.9356 |
| F2 | MLP | 24 | 0.0477 | 0.0613 | 0.8633 |
| F3 | RIDGE | 75 | 0.0386 | 0.0480 | 0.9161 |
| F3 | RF | 75 | 0.0410 | 0.0526 | 0.8995 |
| F3 | MLP | 75 | 0.0445 | 0.0560 | 0.8859 |
| F4 | RIDGE | 87 | 0.0288 | 0.0382 | 0.9469 |
| F4 | RF | 87 | 0.0306 | 0.0409 | 0.9391 |
| F4 | MLP | 87 | 0.0531 | 0.0688 | 0.8280 |

### 2.3. Model Classification Tốt Nhất

- **Algorithm:** SVM
- **Feature Set:** F2
- **Accuracy:** 1.0000
- **F1-macro:** 1.0000

## 5. Kết luận

Pipeline đã được thực hiện thành công với dataset gồm 21608 ảnh.

Model tốt nhất (Baseline):
- **Algorithm:** SVM
- **Feature Set:** F2
- **Accuracy:** 100.00%
- **F1-macro:** 1.0000

---

*Report được tạo tự động bởi pipeline Phase 2*