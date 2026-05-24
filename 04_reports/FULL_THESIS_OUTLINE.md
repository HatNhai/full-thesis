# OUTLINE ĐỀ XUẤT - LUẬN VĂN TỐT NGHIỆP ĐẦY ĐỦ

**Sinh viên:** Vũ Thị Thanh Nhài | **Mã SV:** 2251162093  
**Đề tài:** UAV-DRL Smart Agriculture (Nhánh 02 + Nhánh 06)

---

## MỤC LỤC ĐỀ XUẤT

### PHẦN MỞ ĐẦU
1. Bối cảnh và động lực
2. Bài toán và phạm vi nghiên cứu
3. Mục tiêu và câu hỏi nghiên cứu
4. Đóng góp chính
5. Cấu trúc luận văn

### CHƯƠNG 1. CƠ SỞ LÝ THUYẾT VÀ TỔNG QUAN
1.1. UAV và giám sát nông nghiệp thông minh  
1.2. Deep Reinforcement Learning (DRL) và anomaly-aware  
1.3. Perception trong hệ thống DRL  
1.4. Phát hiện bệnh cây trồng bằng thị giác máy tính  
1.5. Severity (mức độ bệnh) và diễn biến theo thời gian  

### CHƯƠNG 2. PHASE 1 - PHÂN LOẠI BỆNH LÁ CHÈ (NHÁNH 02)
2.1. Dataset High-resolution Tea Leaf Disease  
2.2. Bộ feature F1–F4 (Color, Vegetation, Texture)  
2.3. Pipeline: Index → Extract → Train → Evaluate  
2.4. Kết quả và phân tích  
→ *FullThesis không chứa kết quả Phase 1. Truy vết: HD DATN Nhai/DATN_VuThiThanhNhai.md*

### CHƯƠNG 3. PHASE 2 - DỰ ĐOÁN SEVERITY VÀ TEMPORAL (NHÁNH 06)
3.1. Dataset PlantVillage (Tomato, Potato)  
3.2. Severity labeling (rule-based HSV)  
3.3. Pipeline 6 bước (01→06)  
3.4. Baseline models (Classification + Regression)  
3.5. Temporal-lite models (time_index)  
3.6. Kết quả và so sánh  
→ *Tham khảo: 04_reports/DATN_Phase2_VuThiThanhNhai.md, FINAL_REPORT_PHASE2.md*

### CHƯƠNG 4. TÍCH HỢP VÀ HƯỚNG PHÁT TRIỂN
4.1. Liên kết Phase 1 ↔ Phase 2  
4.2. State vector cho DRL anomaly-aware  
4.3. Hướng phát triển (CNN, LSTM, path planning)  

### KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### TÀI LIỆU THAM KHẢO

### PHỤ LỤC
- Phụ lục A: Bảng kết quả chi tiết (baseline_results, temporal_results)  
- Phụ lục B: Mã nguồn chính (02_code/)  
- Phụ lục C: Minh chứng (06_evidence/)  

---

## BẢNG TRÍCH DẪN FILE TRONG FULLTHESIS

> FullThesis chỉ chứa kết quả Phase 2 (dataset Tomato/Potato). Phase 1 (lá chè) truy vết tại HD DATN Nhai.

| Chương | File tham khảo |
|--------|-----------------|
| Chương 2 (Phase 1) | HD DATN Nhai/DATN_VuThiThanhNhai.md (không trong FullThesis) |
| Chương 3 (Phase 2) | 04_reports/DATN_Phase2_VuThiThanhNhai.md |
| Dataset | 01_dataset/DATASET_ANALYSIS.md |
| Phương pháp | 04_reports/plan.md, REPORT_BASELINE_PHASE2.md |
| Kết quả | 04_reports/FINAL_REPORT_PHASE2.md, 03_figures_tables/*.csv |
| Kiến trúc | 05_reading_guide/ARCHITECTURE.md |
| Truy vết Phase 1 | 07_phase1_trace/HUONG_DAN_TRUY_VET_PHASE1.md |

---

*Outline phục vụ luận văn. FullThesis chỉ lưu Phase 2 (baseline mới, Tomato/Potato).*
