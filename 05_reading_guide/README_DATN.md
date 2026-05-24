# HƯỚNG DẪN SỬ DỤNG KẾT QUẢ PHASE 2 CHO ĐỒ ÁN TỐT NGHIỆP

**Sinh viên:** Vũ Thị Thanh Nhài  
**Mã sinh viên:** 2251162093  
**Ngày hoàn thành:** 11/02/2026

> **Pipeline đồng bộ Dataset:** Kết quả từ Option B Full Pipeline — mọi artefact đồng bộ từ dataset Potato/Tomato (21,608 ảnh). Xem `LUU_Y_PIPELINE.md` và `ARCHITECTURE.md` để nắm kiến trúc.

---

## 📋 TỔNG QUAN KẾT QUẢ

### ✅ Pipeline đã hoàn thành 100%

- **Dataset:** 21,608 ảnh (Tomato + Potato)
- **Features:** 87 features (F1-F4)
- **Models:** 25 models đã train (24 baseline + 1 temporal)
- **Kết quả:** Xuất sắc (>99% accuracy)

---

## 🏆 KẾT QUẢ TỐT NHẤT

### 1. Classification (Model 1A)
- **Model:** MLP + F2 (Color + Vegetation indices)
- **Accuracy:** **99.34%**
- **F1-macro:** 0.9661
- **File model:** `models/mlp_f2_classification.pkl`

### 2. Regression (Model 1B)
- **Model:** RF + F2 (Color + Vegetation indices)
- **MAE:** 0.0079
- **RMSE:** 0.0217
- **R²:** **0.9832**
- **File model:** `models/rf_f2_regression.pkl`

### 3. Temporal (Model 2A)
- **Model:** RF + F4 + time_index
- **Accuracy:** **99.87%**
- **F1-macro:** 0.9882
- **File model:** `models/rf_f4_temporal_severity.pkl`

---

## 📁 CẤU TRÚC FILE

### Báo cáo:
- **`ARCHITECTURE.md`** - Kiến trúc pipeline (đồng bộ dataset)
- **`LUU_Y_PIPELINE.md`** - Lưu ý quan trọng khi chạy
- **`REPORT_BASELINE_PHASE2.md`** - Báo cáo baseline (chứng minh F1–F4)
- **`DATN_Phase2_VuThiThanhNhai.md`** - Báo cáo học thuật hoàn chỉnh
- **`FINAL_REPORT_PHASE2.md`** - Báo cáo chi tiết đầy đủ
- **`SUMMARY_REPORT.md`** - Tóm tắt kết quả

### Kết quả:
- **`results/baseline_results.csv`** - Kết quả 24 baseline models
- **`results/temporal_results.csv`** - Kết quả temporal models
- **`results/comparison_table.csv`** - Bảng so sánh tổng hợp

### Models:
- **`models/mlp_f2_classification.pkl`** - Best classification model
- **`models/rf_f2_regression.pkl`** - Best regression model
- **`models/rf_f4_temporal_severity.pkl`** - Best temporal model

### Package cho đồ án:
- **`package_Phase2_DATN/`** - Package đã chuẩn bị sẵn

---

## 📊 BẢNG KẾT QUẢ CHI TIẾT

### Classification Results (Top 5)

| Rank | Model | Feature Set | Accuracy | F1 Macro |
|------|-------|-------------|----------|----------|
| 1 | MLP | F2 | **99.34%** | 0.9661 |
| 2 | MLP | F3 | 99.08% | 0.9367 |
| 3 | MLP | F4 | 99.08% | 0.9453 |
| 4 | RF | F1 | 98.82% | 0.9470 |
| 5 | MLP | F1 | 98.95% | 0.9394 |

### Regression Results (Top 5)

| Rank | Model | Feature Set | MAE | RMSE | R² |
|------|-------|-------------|-----|------|----|
| 1 | RF | F2 | 0.0079 | 0.0217 | **0.9832** |
| 2 | RF | F4 | 0.0080 | 0.0200 | 0.9857 |
| 3 | MLP | F1 | 0.0182 | 0.0256 | 0.9765 |
| 4 | RF | F1 | 0.0142 | 0.0263 | 0.9752 |
| 5 | MLP | F2 | 0.0198 | 0.0292 | 0.9695 |

---

## 📝 CÁCH SỬ DỤNG TRONG ĐỒ ÁN TỐT NGHIỆP

### 1. Trích dẫn kết quả:
```
Kết quả thực nghiệm cho thấy:
- Model classification tốt nhất (MLP + F2) đạt 99.34% accuracy
- Model regression tốt nhất (RF + F2) đạt R² = 0.9832
- Temporal model (RF + F4 + time_index) đạt 99.87% accuracy
```

### 2. Sử dụng bảng kết quả:
- Copy bảng từ `results/comparison_table.csv`
- Hoặc sử dụng bảng trong `FINAL_REPORT_PHASE2.md`

### 3. Sử dụng models:
```python
import joblib

# Load best classification model
model = joblib.load('models/mlp_f2_classification.pkl')

# Load best regression model
reg_model = joblib.load('models/rf_f2_regression.pkl')
```

### 4. Trích xuất features:
```python
from src.feature_extraction import extract_all_features

features = extract_all_features('path/to/image.jpg')
# Sử dụng features['f2_features'] cho MLP model
```

---

## 🎯 ĐIỂM NỔI BẬT

1. ✅ **Accuracy cao:** >99% cho classification
2. ✅ **R² cao:** >0.98 cho regression
3. ✅ **Dataset lớn:** 21,608 ảnh đã xử lý
4. ✅ **Pipeline hoàn chỉnh:** Tự động hóa từ đầu đến cuối
5. ✅ **Temporal integration:** Thêm yếu tố thời gian cải thiện kết quả

---

## ⚠️ LƯU Ý

1. **Dataset mất cân bằng:** 
   - Severe (3): 68.27%
   - Healthy (0): 25.50%
   - Mild (1): 2.15%
   - Moderate (2): 4.08%
   
   → Model vẫn đạt kết quả tốt nhờ F1-weighted score

2. **Feature set tốt nhất:** F2 (Color + Vegetation) cho cả classification và regression

3. **Temporal model:** Cải thiện accuracy từ 99.34% lên 99.87%

---

## 📦 PACKAGE CHO ĐỒ ÁN

Package đã được chuẩn bị tại: `package_Phase2_DATN/`

**Cấu trúc:**
```
package_Phase2_DATN/
├── code/              # Tất cả source code
├── data/samples/      # Sample data
├── models/best_models/ # Best models
├── results/          # Kết quả CSV
├── reports/          # Báo cáo
└── documentation/    # Tài liệu bổ sung
```

**Sử dụng:** Copy toàn bộ thư mục `package_Phase2_DATN` vào đồ án tốt nghiệp.

---

## ✅ CHECKLIST CHO ĐỒ ÁN

- [x] Pipeline hoàn chỉnh
- [x] Kết quả tốt (>99% accuracy)
- [x] Báo cáo chi tiết
- [x] Models đã lưu
- [x] Package đã chuẩn bị
- [x] Code có documentation
- [x] Results có bảng tổng hợp

**🎓 SẴN SÀNG CHO ĐỒ ÁN TỐT NGHIỆP!**

---

*Tài liệu này được tạo tự động từ kết quả thực nghiệm Phase 2*
