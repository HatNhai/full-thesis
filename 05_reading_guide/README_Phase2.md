# PHASE 2 - NHÁNH 06: PERCEPTION-FUSION THỜI GIAN (SEVERITY-BASED)

Pipeline hoàn chỉnh cho phân loại mức độ bệnh (severity) với yếu tố thời gian, sử dụng New Plant Diseases Dataset.

> **Sinh viên đã hoàn thành Phase 1?** Đọc `HUONG_DAN_DOC_PHASE2.md` để biết Phase 2 gồm gì và cách đọc hiểu. Đọc `ARCHITECTURE.md` để nắm kiến trúc. Đọc `LUU_Y_PIPELINE.md` để biết lưu ý khi chạy pipeline (đồng bộ dataset).

## Mục tiêu

Xây dựng mô hình Perception có yếu tố thời gian (temporal-lite) để dự đoán mức độ bệnh (severity) trên lá cây, phục vụ perception/state cho DRL anomaly-aware.

## Dataset

- **Nguồn:** New Plant Diseases Dataset (PlantVillage) từ Kaggle
- **Subset được sử dụng:**
  - **Tomato:** Early_blight, Late_blight, Septoria_leaf_spot, healthy
  - **Potato:** Early_blight, Late_blight, healthy
- **Tổng số ảnh:** ~21,600 ảnh (sau khi lọc)

## Cấu trúc thư mục

```
Phase2/
├── archive/                    # Dataset gốc (train/val/test)
├── data/
│   ├── filtered/              # Các lớp đã lọc
│   ├── filtered_images_index.csv
│   ├── severity_labels.csv
│   └── leaf_features_with_severity.csv
├── models/                    # Các model đã train
├── results/                   # Kết quả và visualization
│   ├── baseline_results.csv
│   ├── temporal_results.csv
│   ├── comparison_table.csv
│   └── confusion_matrices/
├── src/
│   └── feature_extraction.py  # Module trích xuất feature
├── 01_data_filtering.py       # Lọc dataset
├── 02_severity_labeling.py   # Gán severity labels
├── 03_feature_extraction.py  # Trích xuất features
├── 04_train_baseline.py       # Train Model 1A/1B
├── 05_train_temporal.py       # Train Model 2A/2B
├── 06_evaluation.py          # Đánh giá và visualization
├── run_pipeline.py           # Script master chạy toàn bộ
├── plan.md                    # Kế hoạch chi tiết
└── README.md                 # File này
```

## Cài đặt

```bash
pip install -r ../requirements.txt
# Hoặc cài riêng cho Phase2
pip install numpy pandas scikit-image opencv-python scikit-learn matplotlib seaborn joblib tqdm
```

## Sử dụng

### Chạy toàn bộ pipeline

```bash
# Chạy với sample 1000 ảnh để test nhanh
python run_pipeline.py --sample-size 1000

# Chạy với toàn bộ dataset
python run_pipeline.py

# Chỉ chạy từ bước 3 trở đi (nếu đã có severity labels)
python run_pipeline.py --start-from 3
```

### Chạy từng bước riêng lẻ

**Bước 1: Lọc dataset**
```bash
python 01_data_filtering.py --splits train val
```

**Bước 2: Gán severity labels**
```bash
python 02_severity_labeling.py
```

**Bước 3: Trích xuất features**
```bash
# Với sample nhỏ để test
python 03_feature_extraction.py --sample-size 1000

# Toàn bộ dataset
python 03_feature_extraction.py
```

**Bước 4: Train baseline models**
```bash
python 04_train_baseline.py --feature-sets f1 f2 f3 f4 --models svm rf mlp
```

**Bước 5: Train temporal models**
```bash
python 05_train_temporal.py --feature-sets f4 --models svm rf mlp
```

**Bước 6: Evaluation và visualization**
```bash
python 06_evaluation.py --plot all
```

## Các bộ feature

- **F1:** Color features (12) - RGB + HSV mean & std
- **F2:** Color + Vegetation indices (24) - F1 + VARI, NormG, ExG
- **F3:** Color + Texture (75) - F1 + GLCM + LBP
- **F4:** Full features (99) - F1 + F2 + F3

## Các model

### Model 1A: Severity Classification (4 classes)
- SVM, Random Forest, MLP
- Target: severity level (0, 1, 2, 3)

### Model 1B: Severity Regression
- Ridge, Random Forest Regressor, MLP Regressor
- Target: severity_ratio (0.0 - 1.0)

### Model 2A: Temporal (thêm time_index)
- SVM, Random Forest, MLP
- Input: [features, time_index] với time_index = severity hoặc severity_ratio

## Kết quả

Sau khi chạy xong, các file kết quả sẽ được tạo trong thư mục `results/`:

- `baseline_results.csv`: Kết quả Model 1A/1B
- `temporal_results.csv`: Kết quả Model 2A
- `comparison_table.csv`: Bảng so sánh tổng hợp
- `confusion_matrices/*.png`: Confusion matrix cho model tốt nhất
- `feature_importance.png`: Top 20 feature quan trọng nhất
- `tsne_severity.png`: t-SNE visualization theo severity

## Lưu ý

1. **Thời gian xử lý:** Với ~21,600 ảnh, feature extraction có thể mất 2-3 giờ. Có thể dùng `--sample-size` để test nhanh.
2. **Memory:** Cần đủ RAM để xử lý dataset lớn.
3. **Severity labeling:** Script 02 sử dụng rule-based segmentation, có thể cần điều chỉnh threshold cho dataset khác.
