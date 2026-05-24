# PHÂN TÍCH DATASET TOMATO/POTATO

**Nguồn:** New Plant Diseases Dataset (PlantVillage)  
**Subset:** Tomato + Potato (7 lớp bệnh)  
**Tổng ảnh:** 21,608

## Cấu trúc dữ liệu

### filtered_images_index.csv
- `image_path`: Đường dẫn ảnh
- `crop`: Tomato | Potato
- `disease`: Early_blight | Late_blight | Septoria_leaf_spot | healthy
- `split`: train | val

### severity_labels.csv
- `image_path`, `crop`, `disease`
- `severity`: 0 (Healthy) | 1 (Mild) | 2 (Moderate) | 3 (Severe)
- `severity_ratio`: 0.0 - 1.0 (tỉ lệ diện tích bệnh)
- `split`: train | val

### leaf_features_with_severity.csv
- Metadata + F1 (12), F2 (12), F3 (63) features
- Dùng cho training baseline và temporal

## Phân bố Severity (điển hình)
- Severity 0 (Healthy): ~25.5%
- Severity 1 (Mild): ~2.2%
- Severity 2 (Moderate): ~4.1%
- Severity 3 (Severe): ~68.3%

*Lưu ý: Dataset mất cân bằng, model dùng F1-weighted để đánh giá.*
