# BÁO CÁO BASELINE PHASE 2 (Model 1A + 1B)

**Ngày chạy:** 11/02/2026 (Option B Full Pipeline)  
**Sinh viên:** Vũ Thị Thanh Nhài | **Mã SV:** 2251162093

---

## 1. TỔNG QUAN

- **Dataset:** Potato/Tomato (PlantVillage) — 21,608 ảnh
- **Train:** 17,798 | **Val:** 3,048 | **Test:** 762
- **Mục tiêu:** Chứng minh 4 bộ feature F1–F4 qua ablation (classification + regression)

---

## 2. KẾT QUẢ CLASSIFICATION (Model 1A — Severity Level 0–3)

| Feature Set | Algorithm | Accuracy | F1 Macro | F1 Weighted |
|-------------|-----------|----------|----------|-------------|
| F1 | SVM | 0.9777 | 0.9212 | 0.9774 |
| F1 | RF | 0.9882 | 0.9470 | 0.9880 |
| F1 | MLP | 0.9895 | 0.9394 | 0.9893 |
| F2 | SVM | 0.9829 | 0.9233 | 0.9829 |
| F2 | RF | 0.9869 | 0.9429 | 0.9867 |
| **F2** | **MLP** | **0.9934** | **0.9661** | **0.9933** |
| F3 | SVM | 0.9829 | 0.9276 | 0.9826 |
| F3 | RF | 0.9869 | 0.9565 | 0.9866 |
| F3 | MLP | 0.9908 | 0.9367 | 0.9906 |
| F4 | SVM | 0.9869 | 0.9364 | 0.9869 |
| F4 | RF | 0.9895 | 0.9404 | 0.9893 |
| F4 | MLP | 0.9908 | 0.9453 | 0.9906 |

**Best Classification:** MLP + F2 — Accuracy **99.34%**, F1-macro **0.9661**

---

## 3. KẾT QUẢ REGRESSION (Model 1B — Severity Ratio 0–1)

| Feature Set | Algorithm | MAE | RMSE | R² |
|-------------|-----------|-----|------|-----|
| F1 | RIDGE | 0.0638 | 0.0967 | 0.6643 |
| F1 | RF | 0.0142 | 0.0263 | 0.9752 |
| F1 | MLP | 0.0182 | 0.0256 | 0.9765 |
| F2 | RIDGE | 0.0494 | 0.0775 | 0.7844 |
| **F2** | **RF** | **0.0079** | **0.0217** | **0.9832** |
| F2 | MLP | 0.0198 | 0.0292 | 0.9695 |
| F3 | RIDGE | 0.0404 | 0.0577 | 0.8806 |
| F3 | RF | 0.0156 | 0.0323 | 0.9626 |
| F3 | MLP | 0.0238 | 0.0323 | 0.9626 |
| F4 | RIDGE | 0.0370 | 0.0535 | 0.8974 |
| F4 | RF | 0.0080 | 0.0200 | **0.9857** |
| F4 | MLP | 0.0183 | 0.0261 | 0.9755 |

**Best Regression (theo R²):** RF + F4 — R² **0.9857**, MAE 0.0080  
**Best Regression (theo MAE):** RF + F2 — MAE **0.0079**, R² 0.9832

---

## 4. CHỐT 2 BỘ FEATURE (để so sánh đối chiếu)

| Mục tiêu | Best Feature Set | Best Model | Metric |
|----------|------------------|------------|--------|
| **Classification** | **F2** | MLP + F2 | F1-macro 0.9661 |
| **Regression** | **F4** (hoặc F2) | RF + F4 | R² 0.9857 |

---

## 5. PHÁT TRIỂN LÊN TEMPORAL (Bước 05)

Baseline (bước 04) là nền tảng. Bước 05 **phát triển từ baseline** bằng cách thêm `time_index` vào input:
- Input temporal: [F4] + [time_index] (time_index = severity level)
- Best temporal: RF + F4 + time → **99.87%** (tăng từ 98.95% baseline RF+F4)

→ Xem `PHAT_TRIEN_BASELINE_TEMPORAL.md` để hiểu rõ luồng phát triển.

---

## 6. ARTEFACTS ĐÃ TẠO

- `results/baseline_results.csv`
- `results/confusion_matrices/cm_mlp_f2.png`
- `results/feature_importance.png`
- `results/severity_distribution.png`
- `results/tsne_severity.png`
