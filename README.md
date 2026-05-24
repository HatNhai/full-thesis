# FULLTHESIS - KẾT QUẢ PHASE 2 (BASELINE MỚI - DATASET TOMATO/POTATO)

**Sinh viên:** Vũ Thị Thanh Nhài  
**Mã sinh viên:** 2251162093  
**Đề tài:** Nhánh 06 (Perception-Fusion Thời Gian)

> **Lưu ý:** Chỉ chứa kết quả Phase 2 (đồng bộ dataset Tomato/Potato).
> **Minh chứng:** Xem folder **Thesis19h0019032026** (cùng cấp với FullThesis).

---

## CẤU TRÚC

```
FullThesis/
├── 01_dataset/              # 1. Dataset Tomato/Potato (21,608 ảnh)
├── 02_code/                 # 2. Code Phase 2 (01→06)
├── 03_figures_tables/      # 3. Figure, Table kết quả Phase 2
├── 04_reports/             # 4. Report Phase 2 (baseline mới)
├── 05_reading_guide/       # 5. Hướng dẫn đọc
├── 07_phase1_trace/        # 7. Hướng dẫn truy vết Phase 1 (lá chè)
└── README.md

Thesis19h0019032026/        # 6. Minh chứng (CSV, pkl) — folder riêng
├── baseline_results.csv
├── temporal_results.csv
├── comparison_table.csv
├── filtered_images_index.csv
├── severity_labels.csv
├── models/
└── README.md
```

## BẮT ĐẦU ĐỌC

1. **05_reading_guide/HUONG_DAN_DOC_FULLTHESIS.md** - Hướng dẫn tổng quan
2. **05_reading_guide/ARCHITECTURE.md** - Kiến trúc Phase 2
3. **Thesis19h0019032026/** - Minh chứng (CSV, pkl)
4. **07_phase1_trace/** - Truy vết Phase 1 (xem thư mục gốc HD DATN Nhai)

## KẾT QUẢ CHÍNH (Phase 2 - Dataset Tomato/Potato)

| Loại | Model | Metric |
|------|-------|--------|
| Classification | MLP + F2 | 99.34% accuracy |
| Regression | RF + F4 | R² 0.9857 |
| Temporal | RF + F4 + time | 99.87% accuracy |

---

*Thư mục gốc: HD DATN Nhai*
