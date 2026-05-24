# QUY TRÌNH PHÁT TRIỂN: BASELINE MỚI → TÍCH HỢP YẾU TỐ THỜI GIAN

**Sinh viên:** Vũ Thị Thanh Nhài | **Mã SV:** 2251162093  
**Dataset:** Tomato/Potato (21,608 ảnh) — đồng bộ toàn bộ pipeline

---

## 1. TỔNG QUAN

Phase 2 (Nhánh 06) được xây dựng **hoàn toàn trên dataset Tomato/Potato**, không dùng dataset lá chè. Luồng phát triển:

```
[01→02→03] Chuẩn bị dữ liệu
      │
      ▼
[04] BASELINE MỚI  ←── Nền tảng (chứng minh F1-F4 trên Tomato/Potato)
      │
      ▼
[05] TEMPORAL      ←── Phát triển TỪ baseline: thêm time_index
      │
      ▼
[06] Đánh giá
```

---

## 2. BƯỚC 04 — BASELINE MỚI (NỀN TẢNG)

**Mục đích:** Xây dựng nền tảng dự đoán severity trên dataset Tomato/Potato.

### 2.1. Input
- `leaf_features_with_severity.csv` (từ bước 03)
- Feature F1, F2, F3, F4
- Target: severity (0–3) hoặc severity_ratio (0–1)

### 2.2. Models
- **Model 1A — Classification:** F1/F2/F3/F4 × SVM/RF/MLP → severity level
- **Model 1B — Regression:** F1/F2/F3/F4 × Ridge/RF/MLP → severity_ratio

### 2.3. Kết quả Baseline (chốt)
| Loại | Best Model | Metric |
|------|------------|--------|
| Classification | MLP + F2 | Accuracy 99.34%, F1-macro 0.9661 |
| Regression | RF + F4 | R² 0.9857, MAE 0.0080 |

**Baseline RF + F4 (classification):** Accuracy 98.95% — dùng làm cơ sở để phát triển temporal.

---

## 3. BƯỚC 05 — TEMPORAL (PHÁT TRIỂN TỪ BASELINE)

**Mục đích:** Tích hợp yếu tố thời gian để nắm bắt mức độ bệnh tốt hơn.

### 3.1. Ý tưởng
- **Baseline** chỉ dùng feature ảnh (F1–F4) → dự đoán severity.
- **Temporal** thêm `time_index` = proxy cho thời gian (severity level hoặc severity_ratio).
- Mô hình "biết" giai đoạn bệnh → cải thiện dự đoán.

### 3.2. Phát triển từ Baseline
- **Kế thừa:** Feature set F4 từ baseline (best full feature).
- **Bổ sung:** time_index = severity level (0, 1, 2, 3).
- **Input mới:** [F4 features] + [time_index] → 88 features (87 + 1).
- **Model:** RF + F4 + time_index (cùng thuật toán RF, thêm 1 feature).

### 3.3. So sánh Baseline vs Temporal

| Model | Input | Accuracy |
|-------|-------|----------|
| **Baseline RF + F4** | Chỉ F4 (87 features) | 98.95% |
| **Temporal RF + F4 + time** | F4 + time_index (88 features) | **99.87%** |

**Cải thiện:** +0.92% accuracy khi thêm time_index.

---

## 4. SƠ ĐỒ PHÁT TRIỂN

```
                    BASELINE MỚI (Bước 04)
                    ─────────────────────
                    Dataset: Tomato/Potato
                           │
         ┌─────────────────┼─────────────────┐
         ▼                 ▼                 ▼
    Model 1A           Model 1B          (Chốt best)
    Classification     Regression
    MLP+F2: 99.34%     RF+F4: R² 0.9857
         │                 │
         └────────┬────────┘
                  │
                  ▼
            TEMPORAL (Bước 05)
            ─────────────────
            Phát triển TỪ baseline
                  │
                  ▼
    [F4] + [time_index] × RF
                  │
                  ▼
    RF + F4 + time: 99.87%
    (tăng từ 98.95%)
```

---

## 5. LƯU Ý

1. **Baseline và Temporal dùng chung dataset** — Tomato/Potato (21,608 ảnh).
2. **Temporal không thay thế baseline** — là mở rộng, thêm time_index.
3. **time_index** trong thực tế có thể lấy từ: sensor, timestamp, hoặc ước lượng từ ảnh trước đó.
4. **Pipeline đã chạy đầy đủ** — Option B Full, mọi artefact đồng bộ.

---

*Tài liệu này làm rõ luồng phát triển từ Baseline mới lên Temporal trong Phase 2.*
