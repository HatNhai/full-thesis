# HƯỚNG DẪN ĐỌC VÀ HIỂU PHASE 2

**Dành cho sinh viên đã hoàn thành Phase 1 (Nhánh 02) chuyển sang Phase 2 (Nhánh 06)**

> **Pipeline đồng bộ Dataset:** Phase 2 đã build lại (Option B Full). Mọi kết quả xuất phát từ dataset Potato/Tomato (21,608 ảnh). Đọc `LUU_Y_PIPELINE.md` để biết lưu ý quan trọng.

---

## 1. BẠN ĐÃ BIẾT GÌ TỪ PHASE 1?

Ở Phase 1, bạn đã làm:
- **Dataset:** Tea leaf disease (4 lớp: Healthy, Leaf blight, Tea red leaf spot, Tea red scab)
- **Feature:** F1 (Color), F2 (Color+Vegetation), F3 (Color+Texture), F4 (Full)
- **Output:** Phân loại *loại bệnh* (disease type)
- **Pipeline:** Index → Extract features → Train (SVM/RF) → Evaluate

---

## 2. PHASE 2 THÊM GÌ SO VỚI PHASE 1?

| Nội dung | Phase 1 | Phase 2 |
|----------|---------|---------|
| **Dataset** | Tea leaf (1 cây) | PlantVillage (Tomato, Potato) |
| **Câu hỏi** | Có bệnh gì? | Bệnh ở **mức độ nào**? |
| **Output** | 4 lớp bệnh cố định | Severity 0–3 + severity_ratio |
| **Yếu tố mới** | - | **Severity labeling** + **time_index** (temporal) |
| **Số bước** | 3 bước | 6 bước |

**Ý nghĩa:** Phase 2 mô hình hóa *diễn biến bệnh theo thời gian* (nhẹ → trung bình → nặng), phục vụ DRL anomaly-aware.

---

## 3. THỨ TỰ ĐỌC ĐỂ HIỂU PHASE 2

### Bước 1: Đọc kiến trúc tổng thể
- **File:** `ARCHITECTURE.md` (cùng thư mục Phase2)
- **Mục đích:** Nắm Phase 1 và Phase 2 liên kết thế nào, F1–F4 được tái sử dụng ra sao.

### Bước 2: Đọc kế hoạch Phase 2
- **File:** `plan.md`
- **Mục đích:** Hiểu yêu cầu chi tiết từng phần (lọc dữ liệu, severity, feature, model, đánh giá).

### Bước 3: Đọc hướng dẫn chạy
- **File:** `README.md`
- **Mục đích:** Cấu trúc thư mục, lệnh chạy, cài đặt.

### Bước 4: Hiểu quy trình phát triển Baseline → Temporal
- **File:** `PHAT_TRIEN_BASELINE_TEMPORAL.md`
- **Mục đích:** Luồng rõ ràng: Baseline mới (04) trên Tomato/Potato → Temporal (05) phát triển TỪ baseline bằng cách thêm time_index.

### Bước 5: Đọc code theo thứ tự pipeline
- `01_data_filtering.py` → Lọc subset PlantVillage
- `02_severity_labeling.py` → Gán severity (rule-based HSV)
- `03_feature_extraction.py` → Trích F1–F4
- `04_train_baseline.py` → Baseline: Model 1A (classification), 1B (regression)
- `05_train_temporal.py` → Temporal: phát triển TỪ baseline, thêm time_index
- `06_evaluation.py` → So sánh, visualization

### Bước 6: Đọc báo cáo và kết quả
- `REPORT_BASELINE_PHASE2.md` — Báo cáo baseline (chứng minh F1–F4)
- `DATN_Phase2_VuThiThanhNhai.md` — Báo cáo học thuật
- `FINAL_REPORT_PHASE2.md` — Báo cáo chi tiết
- `SUMMARY_REPORT.md` — Tóm tắt kết quả

---

## 4. CÁCH ĐỌC TỪNG LOẠI FILE

### 4.1. File CSV (dữ liệu trung gian)

| File | Ý nghĩa | Cột quan trọng |
|------|---------|----------------|
| `filtered_images_index.csv` | Danh sách ảnh sau lọc | image_path, crop, disease, split |
| `severity_labels.csv` | Nhãn severity cho mỗi ảnh | severity (0–3), severity_ratio (0–1) |
| `leaf_features_with_severity.csv` | Feature + metadata | f1_*, f2_*, f3_*, severity, final_split |

**Cách đọc:** Mở bằng Excel hoặc `pd.read_csv()`, xem vài dòng đầu để hiểu cấu trúc.

### 4.2. File kết quả (results/)

| File | Ý nghĩa |
|------|----------|
| `baseline_results.csv` | Kết quả 24 model baseline (classification + regression) |
| `temporal_results.csv` | Kết quả model có time_index |
| `comparison_table.csv` | Bảng so sánh tổng hợp |

**Cách đọc:** So sánh cột `test_accuracy`, `test_f1_macro`, `test_r2`, `test_mae` để chọn model tốt nhất.

### 4.3. File báo cáo

| File | Dùng khi nào |
|------|--------------|
| `ARCHITECTURE.md` | Cần hiểu tổng quan, liên kết Phase 1–2 |
| `plan.md` | Cần hiểu yêu cầu kỹ thuật chi tiết |
| `README.md` | Cần chạy code, cài đặt |
| `DATN_Phase2_VuThiThanhNhai.md` | Viết đồ án, trích dẫn kết quả |
| `SUMMARY_REPORT.md` | Xem nhanh kết quả chính |

---

## 5. CÁC KHÁI NIỆM CẦN NẮM

### Severity (mức độ bệnh)
- **0:** Healthy (khỏe)
- **1:** Mild (< 15% diện tích tổn thương)
- **2:** Moderate (15–40%)
- **3:** Severe (> 40%)

### severity_ratio
- Tỉ lệ diện tích vùng bệnh / diện tích lá (0.0 – 1.0)
- Dùng cho regression (Model 1B)

### time_index
- Feature bổ sung = severity level hoặc severity_ratio
- Cho phép mô hình "biết" giai đoạn bệnh → Model 2A (temporal-lite)

### Model 1A vs 1B vs 2A
- **1A:** Classification 4 lớp severity (SVM, RF, MLP)
- **1B:** Regression severity_ratio (Ridge, RF Reg, MLP Reg)
- **2A:** Classification có thêm time_index (temporal)

---

## 6. SƠ ĐỒ ĐỌC NHANH

```
ARCHITECTURE.md  ──►  plan.md  ──►  README.md
        │                   │              │
        ▼                   ▼              ▼
   Hiểu liên kết      Hiểu yêu cầu     Biết chạy code
   Phase 1 ↔ 2        kỹ thuật        và cấu trúc
        │                   │              │
        └───────────────────┴──────────────┘
                            │
                            ▼
                    01 → 02 → 03 → 04 → 05 → 06
                    (Đọc code theo thứ tự pipeline)
                            │
                            ▼
              DATN_Phase2 / FINAL_REPORT / SUMMARY
              (Đọc báo cáo để viết đồ án)
```

---

## 7. GỢI Ý KHI VIẾT ĐỒ ÁN

1. **Phần phương pháp:** Tham khảo `plan.md` và `DATN_Phase2_VuThiThanhNhai.md`.
2. **Phần kết quả:** Copy bảng từ `FINAL_REPORT_PHASE2.md` hoặc `results/comparison_table.csv`.
3. **Phần kiến trúc:** Dùng sơ đồ ASCII từ `ARCHITECTURE.md`.
4. **Phần thảo luận:** Xem mục "Thảo luận" trong `DATN_Phase2_VuThiThanhNhai.md`.

---

## 8. TÓM TẮT

| Bạn cần | Đọc file |
|---------|----------|
| Hiểu Phase 1 và Phase 2 liên kết thế nào | `ARCHITECTURE.md` |
| **Hiểu luồng Baseline → Temporal** | `PHAT_TRIEN_BASELINE_TEMPORAL.md` |
| Lưu ý khi chạy pipeline | `LUU_Y_PIPELINE.md` |
| Hiểu yêu cầu Phase 2 chi tiết | `plan.md` |
| Chạy pipeline, cài đặt | `README.md` |
| Hiểu từng bước xử lý | `01_*.py` → `06_*.py` |
| Xem kết quả baseline (F1–F4) | `REPORT_BASELINE_PHASE2.md` |
| Viết báo cáo đồ án | `DATN_Phase2_VuThiThanhNhai.md` |
| Xem kết quả nhanh | `SUMMARY_REPORT.md` |

---

*Tài liệu này bổ sung cho ARCHITECTURE.md, tập trung vào cách đọc và hiểu Phase 2. Pipeline đã đồng bộ dataset (Option B Full).*
