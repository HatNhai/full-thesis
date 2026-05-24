# LƯU Ý QUAN TRỌNG - PIPELINE PHASE 2

**Sinh viên:** Vũ Thị Thanh Nhài | **Mã SV:** 2251162093

---

## 1. PIPELINE ĐỒNG BỘ DATASET

Pipeline Phase 2 đã được **build lại** (Option B Full) để đảm bảo mọi kết quả xuất phát từ **cùng một dataset** (Potato/Tomato, 21,608 ảnh).

**Thứ tự chạy bắt buộc:**
```
01_data_filtering → 02_severity_labeling → 03_feature_extraction → 04_train_baseline → 05_train_temporal → 06_evaluation
```

**Lưu ý:** Nếu chạy lại từ bước giữa (ví dụ 04), cần đảm bảo các file đầu vào (severity_labels.csv, leaf_features_with_severity.csv) đã có và đúng.

---

## 2. CHỨNG MINH 4 BỘ FEATURE (F1–F4)

- **Bước 04 (baseline)** = Phase 1' — ablation F1/F2/F3/F4 cho classification + regression.
- **Chốt 2 bộ:**
  - **Classification:** F2 (MLP+F2 — F1-macro cao nhất)
  - **Regression:** F4 (RF+F4 — R² cao nhất) hoặc F2 (RF+F2 — MAE thấp nhất)

---

## 3. THỜI GIAN CHẠY ƯỚC LƯỢNG

| Bước | Thời gian (21k ảnh) |
|------|---------------------|
| 01_filtering | ~10 giây |
| 02_severity | ~3 phút |
| 03_feature | ~9 phút |
| 04_baseline | ~3 phút |
| 05_temporal | ~5 giây |
| 06_evaluation | ~10 giây |

---

## 4. LỆNH CHẠY NHANH

**Chạy toàn bộ (từ thư mục Phase2):**
```powershell
python run_pipeline.py
```

**Chạy từng bước:**
```powershell
python 01_data_filtering.py --splits train val
python 02_severity_labeling.py --no-visualize
python 03_feature_extraction.py
python 04_train_baseline.py --feature-sets f1 f2 f3 f4 --models svm rf mlp
python 05_train_temporal.py --feature-sets f4 --models rf
python 06_evaluation.py --plot comparison confusion importance distribution
```

---

## 5. FILE QUAN TRỌNG KHÔNG NÊN XÓA

- `data/severity_labels.csv` — nhãn severity
- `data/leaf_features_with_severity.csv` — feature đã trích
- `results/baseline_results.csv` — kết quả baseline
- `results/temporal_results.csv` — kết quả temporal
- `models/*.pkl` — model đã train

---

## 6. KHI NÀO CẦN CHẠY LẠI

| Thay đổi | Cần chạy lại |
|----------|--------------|
| Đổi dataset (thêm/bớt ảnh) | 01 → 06 |
| Đổi threshold severity | 02 → 06 |
| Đổi định nghĩa feature | 03 → 06 |
| Chỉ đổi hyperparameter model | 04 (và 05 nếu dùng temporal) |
| Chỉ cần thêm plot | 06 |
