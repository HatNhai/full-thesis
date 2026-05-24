# KIẾN TRÚC TỔNG THỂ - ĐỒ ÁN UAV-DRL SMART AGRICULTURE

**Sinh viên:** Vũ Thị Thanh Nhài | **Mã SV:** 2251162093  
**Cập nhật:** Pipeline đồng bộ Dataset (Option B Full Pipeline)

---

## 1. TỔNG QUAN LIÊN KẾT PHASE 1 VÀ PHASE 2

```
                    ┌─────────────────────────────────────────────────────────────────┐
                    │         LUẬN ÁN TỔNG THỂ: UAV - DRL - SMART AGRICULTURE         │
                    │                    (Perception → State → DRL Agent)              │
                    └─────────────────────────────────────────────────────────────────┘
                                              │
                    ┌─────────────────────────┴─────────────────────────┐
                    │                                                   │
                    ▼                                                   ▼
    ┌───────────────────────────────┐                   ┌───────────────────────────────┐
    │   PHASE 1 - NHÁNH 02          │                   │   PHASE 2 - NHÁNH 06           │
    │   Phân loại bệnh lá chè      │                   │   Potato/Tomato (21,608 ảnh)   │
    │   Tea leaf (4 lớp)           │                   │   Baseline + Temporal          │
    └───────────────────────────────┘                   └───────────────────────────────┘
                    │                                                   │
                    │  ┌─────────────────────────────────────────────┐  │
                    └──│  NỀN TẢNG CHUNG: Feature Extraction (F1-F4) │──┘
                       │  F1: Color | F2: Color+Veg | F3: Color+Tex  │
                       │  F4: Full (F1+F2+F3)                        │
                       └─────────────────────────────────────────────┘
                                              │
                                              ▼
                    ┌─────────────────────────────────────────────────────────────────┐
                    │  OUTPUT: Bộ feature + Model → State vector cho DRL anomaly-aware  │
                    └─────────────────────────────────────────────────────────────────┘
```

---

## 2. PHASE 2 - PIPELINE ĐỒNG BỘ DATASET (6 BƯỚC)

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│  PHASE 2 - PIPELINE ĐÃ BUILD LẠI (Option B Full - Đồng bộ Dataset Potato/Tomato)           │
└─────────────────────────────────────────────────────────────────────────────────────────────┘

  [01] DATA FILTERING              [02] SEVERITY LABELING
  ───────────────────             ─────────────────────
  archive/ (PlantVillage)           data/filtered/*.jpg
       │                                 │
       │  Lọc 7 lớp:                     │  Rule-based HSV
       │  Tomato: Early/Late/Septoria/    │  severity 0-3,
       │  Potato: Early/Late/healthy      │  severity_ratio
       ▼                                 ▼
  filtered_images_index.csv        severity_labels.csv
  (21,608 ảnh)                     (path, crop, disease, severity, severity_ratio, split)
       │                                 │
       └────────────────┬────────────────┘
                        │
                        ▼
  [03] FEATURE EXTRACTION
  ───────────────────────
  Mỗi ảnh ──► F1(12) + F2(12) + F3(63) = F4(87)
                        │
                        ▼
              leaf_features_with_severity.csv
                        │
                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────────────────┐
  │  [04] BASELINE MỚI (nền tảng)          [05] TEMPORAL (phát triển TỪ baseline)          │
  │  ─────────────────────────────         ────────────────────────────────────            │
  │  Dataset: Tomato/Potato (21,608 ảnh)    Kế thừa F4 từ baseline + thêm time_index      │
  │                                                                                          │
  │  Model 1A - Classification:                    Model 2A - Temporal-lite:                │
  │  F1/F2/F3/F4 × SVM/RF/MLP ──► severity 0-3    [F4] + [time_index] × RF                  │
  │                                                                                          │
  │  Model 1B - Regression:                       Baseline RF+F4: 98.95%                      │
  │  F1/F2/F3/F4 × Ridge/RF/MLP ──► severity_ratio  →  Temporal RF+F4+time: 99.87% (+0.92%)  │
  │                                                                                          │
  │  Best 1A: MLP+F2 (99.34%) | Best 1B: RF+F4 (R² 0.9857)                                   │
  └─────────────────────────────────────────────────────────────────────────────────────────┘
                        │
                        ▼
  [06] EVALUATION
  ───────────────
  • comparison_table.csv
  • confusion_matrices/cm_mlp_f2.png
  • feature_importance.png
  • severity_distribution.png
  • tsne_severity.png
```

---

## 3. LUỒNG DỮ LIỆU (ĐỒNG BỘ DATASET)

```
  PlantVillage (archive/)
        │
        ▼
  [01] filtered_images_index.csv  ──►  [02] severity_labels.csv
        (path, crop, disease, split)        (path, crop, disease, severity, severity_ratio)
        │                                        │
        └────────────────────┬───────────────────┘
                             │
                             ▼
  [03] leaf_features_with_severity.csv
        (path, crop, disease, severity, severity_ratio, split, f1_*, f2_*, f3_*)
                             │
              ┌──────────────┴──────────────┐
              ▼                              ▼
  [04] baseline_results.csv         [05] temporal_results.csv
        (24 models)                        (RF+F4+time)
              │                              │
              └──────────────┬───────────────┘
                             ▼
  [06] comparison_table.csv + plots
```

---

## 4. CẤU TRÚC THƯ MỤC PHASE 2

```
Phase2/
├── archive/                    # Dataset gốc (train/val)
├── data/
│   ├── filtered/               # Ảnh đã lọc (21,608)
│   ├── filtered_images_index.csv
│   ├── severity_labels.csv
│   └── leaf_features_with_severity.csv
├── models/
│   ├── mlp_f2_classification.pkl
│   ├── rf_f4_regression.pkl
│   ├── rf_f4_temporal_severity.pkl
│   └── *_scaler.pkl
├── results/
│   ├── baseline_results.csv
│   ├── temporal_results.csv
│   ├── comparison_table.csv
│   ├── confusion_matrices/
│   ├── feature_importance.png
│   ├── severity_distribution.png
│   └── tsne_severity.png
├── src/feature_extraction.py
├── 01_data_filtering.py
├── 02_severity_labeling.py
├── 03_feature_extraction.py
├── 04_train_baseline.py
├── 05_train_temporal.py
├── 06_evaluation.py
├── run_pipeline.py
├── ARCHITECTURE.md
├── HUONG_DAN_DOC_PHASE2.md
├── LUU_Y_PIPELINE.md
├── REPORT_BASELINE_PHASE2.md
├── FINAL_REPORT_PHASE2.md
└── README_DATN.md
```

---

## 5. KẾT QUẢ CHỐT (Pipeline đồng bộ)

| Loại | Model | Metric |
|------|-------|--------|
| **Classification** | MLP + F2 | Accuracy 99.34%, F1-macro 0.9661 |
| **Regression** | RF + F4 | R² 0.9857, MAE 0.0080 |
| **Temporal** | RF + F4 + time_index | Accuracy 99.87%, F1-macro 0.9882 |

---

## 6. TÓM TẮT

1. **Phase 2** dùng dataset **Potato/Tomato** (21,608 ảnh), pipeline 6 bước.
2. **Baseline (04)** = Phase 1' — chứng minh 4 bộ feature F1–F4 qua ablation.
3. **Temporal (05)** thêm time_index → cải thiện accuracy lên 99.87%.
4. Pipeline đã **build lại** (Option B Full) — mọi artefact đồng bộ từ cùng dataset.
