# ĐỒ ÁN TỐT NGHIỆP - PHASE 2

**Đề tài:** Mô hình Perception có yếu tố thời gian để dự đoán mức độ bệnh trên lá cây (Perception-Fusion Thời Gian - Severity-based)

**Sinh viên thực hiện:** Vũ Thị Thanh Nhài  
**Mã sinh viên:** 2251162093

---

## MỤC LỤC

1. [Mở đầu](#1-mở-đầu)
2. [Cơ sở lý thuyết và tổng quan nghiên cứu](#2-cơ-sở-lý-thuyết-và-tổng-quan-nghiên-cứu)
3. [Dữ liệu và phương pháp](#3-dữ-liệu-và-phương-pháp)
4. [Kết quả thực nghiệm](#4-kết-quả-thực-nghiệm)
5. [Thảo luận](#5-thảo-luận)
6. [Kết luận và hướng phát triển](#6-kết-luận-và-hướng-phát-triển)
7. [Tài liệu tham khảo](#7-tài-liệu-tham-khảo)

---

## 1. MỞ ĐẦU

### 1.1. Bối cảnh và động lực

Trong bối cảnh ứng dụng UAV (Unmanned Aerial Vehicle) và Deep Reinforcement Learning (DRL) vào giám sát nông trại thông minh, việc xây dựng module Perception hiệu quả đóng vai trò nền tảng. Module Perception không chỉ cần phát hiện và phân loại bệnh cây trồng mà còn phải ước lượng mức độ bệnh (severity) để cung cấp thông tin trạng thái cho các thuật toán DRL anomaly-aware.

Nhánh 02 trước đó đã xây dựng pipeline phân loại bệnh lá chè dựa trên các bộ feature truyền thống (màu sắc, vegetation indices, texture) và classifier (SVM, Random Forest). Tuy nhiên, bài toán phân loại 4 lớp cố định chưa mô hình hóa được diễn biến bệnh theo thời gian.

**Nhánh 06 (Phase 2)** bổ sung yếu tố **severity (mức độ bệnh) như proxy cho thời gian**, mô hình hóa diễn biến bệnh theo các giai đoạn ordinal (0: Healthy → 1: Mild → 2: Moderate → 3: Severe). Điều này phù hợp với thực tế: bệnh phát triển theo thời gian, mức độ tổn thương tăng dần, và agent DRL cần thông tin cập nhật để quyết định path planning.

### 1.2. Bài toán và phạm vi của đồ án

**Bài toán cụ thể:** 
- Dự đoán mức độ bệnh (severity level 0–3 và severity_ratio 0.0–1.0) trên ảnh lá cây trồng (Tomato, Potato) từ dataset PlantVillage.
- Xây dựng mô hình temporal-lite bằng cách tích hợp thông tin "thời gian" (time_index) vào feature vector.

**Phạm vi nghiên cứu:**
- Làm việc trên New Plant Diseases Dataset (PlantVillage) — subset lọc 2 cây (Tomato, Potato) với các bệnh Early_blight, Late_blight, Septoria_leaf_spot, healthy.
- Gán severity tự động bằng rule-based segmentation (HSV thresholding để ước lượng diện tích vùng bệnh).
- Tái sử dụng pipeline feature extraction từ Nhánh 02: F1 (Color), F2 (Color + Vegetation), F3 (Color + Texture), F4 (Full).
- So sánh baseline models (không có thời gian) với temporal-lite models (có time_index).
- Không thực hiện LSTM/sequence modeling trong phạm vi đồ án này.

### 1.3. Mục tiêu và câu hỏi nghiên cứu

**Mục tiêu tổng quát:** Xây dựng mô hình Perception có yếu tố thời gian để dự đoán severity trên lá cây, phục vụ perception/state cho DRL anomaly-aware.

**Mục tiêu cụ thể:**
1. Chuẩn bị và gán nhãn severity cho dataset PlantVillage (rule-based).
2. Trích xuất các bộ feature F1–F4 và huấn luyện baseline models (classification + regression).
3. Huấn luyện temporal-lite models với time_index.
4. So sánh hiệu năng, rút ra khuyến nghị về bộ feature và cấu trúc mô hình.

**Câu hỏi nghiên cứu:**
- Severity labeling bằng rule-based có hợp lý không? Phân bố severity có cân đối không?
- Feature nào quan trọng nhất cho severity prediction: Color, Vegetation indices hay Texture?
- Thêm time_index có cải thiện độ chính xác so với model chỉ dùng feature ảnh không?

### 1.4. Đóng góp chính của đồ án

1. **Pipeline hoàn chỉnh:** Từ lọc dữ liệu → gán severity → trích feature → huấn luyện → đánh giá.
2. **Đánh giá định lượng:** So sánh 4 bộ feature và 3 thuật toán (SVM, RF, MLP) cho cả classification và regression.
3. **Tích hợp temporal-lite:** Chứng minh thêm time_index cải thiện accuracy.
4. **Đề xuất mô hình:** MLP + F2 cho classification; RF + F2/F4 cho regression; RF + F4 + time_index cho temporal.

---

## 2. CƠ SỞ LÝ THUYẾT VÀ TỔNG QUAN NGHIÊN CỨU

### 2.1. Tổng quan về severity và diễn biến bệnh theo thời gian

**Severity (mức độ bệnh)** được định nghĩa theo tỉ lệ diện tích lá bị tổn thương so với tổng diện tích lá:
- **Level 0 (Healthy):** Không có dấu hiệu bệnh.
- **Level 1 (Mild):** < 15% diện tích tổn thương.
- **Level 2 (Moderate):** 15–40% diện tích tổn thương.
- **Level 3 (Severe):** > 40% diện tích tổn thương.

Severity được xem như **proxy cho thời gian** vì bệnh thường phát triển theo trình tự: khỏe mạnh → nhẹ → trung bình → nặng. Mô hình nhận biết severity giúp agent DRL ước lượng "giai đoạn hiện tại" của bệnh để điều chỉnh hành động.

### 2.2. Rule-based severity labeling

**Phương pháp:** Sử dụng segmentation dựa trên HSV để tách vùng lá xanh (healthy) khỏi vùng bệnh (nâu, vàng, đen).

**Các bước chính:**
1. Chuyển ảnh sang HSV.
2. Tạo mask "lá xanh khỏe" bằng threshold H, S, V.
3. Loại bỏ background (V < 30 hoặc V > 240).
4. Vùng bệnh = pixel thuộc lá nhưng không thuộc vùng xanh.
5. Áp dụng morphological opening để giảm noise.
6. Tính severity_ratio = diện tích vùng bệnh / diện tích lá.
7. Mapping: healthy → 0; ratio < 0.15 → 1; ratio < 0.40 → 2; else → 3.

**Ưu điểm:** Không cần annotation thủ công. **Nhược điểm:** Phụ thuộc vào threshold, có thể sai với ảnh nền phức tạp.

### 2.3. Feature groups (F1–F4)

**F1 – Color (12 features):** Mean và std của R, G, B, H, S, V.

**F2 – Color + Vegetation (24 features):** F1 + VARI, Normalized Green, ExG (Excess Green); mỗi index có mean, std, p10, p90.

**F3 – Color + Texture (75 features):** F1 + GLCM (contrast, homogeneity, energy, correlation) + LBP histogram (59 bins).

**F4 – Full (87 features):** F1 + F2 + F3.

### 2.4. Thuật toán phân loại và hồi quy

**SVM (RBF kernel):** Tìm siêu phẳng phân tách tối ưu trong không gian kernel. Cần chuẩn hóa feature.

**Random Forest:** Ensemble của cây quyết định, robust với feature không chuẩn hóa, có thể xuất feature importance.

**MLP (Multilayer Perceptron):** Mạng neural đơn giản (128–64 hidden units), ReLU activation. Cần chuẩn hóa feature.

**Ridge Regression:** Hồi quy tuyến tính với L2 regularization, phù hợp cho regression severity_ratio.

### 2.5. Temporal-lite integration

**Ý tưởng:** Thêm `time_index` vào feature vector. time_index có thể là:
- severity level (0, 1, 2, 3),
- severity_ratio (0.0–1.0),
- hoặc giá trị chuẩn hóa tương ứng.

**Mục tiêu:** Cho phép mô hình "biết" giai đoạn bệnh, cải thiện dự đoán khi có thông tin thời gian.

---

## 3. DỮ LIỆU VÀ PHƯƠNG PHÁP

### 3.1. Mô tả dataset PlantVillage

**Nguồn gốc:** New Plant Diseases Dataset (PlantVillage) từ Kaggle — ~87,000 ảnh, 38 lớp (14 loại cây, nhiều bệnh + healthy).

**Subset lọc cho Nhánh 06:**
- **Cây trồng:** Tomato, Potato
- **Lớp:** Tomato_Early_blight, Tomato_Late_blight, Tomato_Septoria_leaf_spot, Tomato_healthy; Potato_Early_blight, Potato_Late_blight, Potato_healthy

**Số lượng sau lọc:** 21,608 ảnh
- Tomato: 13,549 ảnh
- Potato: 8,059 ảnh

**Phân bố severity:**

| Severity | Mô tả    | Số ảnh | Tỉ lệ   |
|----------|----------|--------|---------|
| 0        | Healthy  | 5,510  | 25.50%  |
| 1        | Mild     | 465    | 2.15%   |
| 2        | Moderate | 881    | 4.08%   |
| 3        | Severe   | 14,752 | 68.27%  |

**Nhận xét:** Dataset mất cân bằng — lớp Severe chiếm đa số. Stratified splitting được sử dụng để giữ tỉ lệ trong train/val/test.

### 3.2. Quy trình chuẩn bị dữ liệu

**Bước 1 – Lọc dữ liệu (01_data_filtering.py):**
- Quét thư mục `data/raw`, sao chép các lớp đã chọn vào `data/filtered`.
- Tạo `data/filtered_images_index.csv` với các cột: image_path, crop, disease, original_label, split (train/valid).

**Bước 2 – Gán severity (02_severity_labeling.py):**
- Rule-based segmentation cho mỗi ảnh.
- Lưu `data/severity_labels.csv`: image_path, crop, disease, severity, severity_ratio.

**Bước 3 – Trích feature (03_feature_extraction.py):**
- Đọc `severity_labels.csv`, trích F1–F4 cho mỗi ảnh.
- Lưu `data/leaf_features_with_severity.csv` kèm cột final_split (train/val/test).

### 3.3. Chiến lược chia tập train/validation/test

- Sử dụng split gốc (train/valid) làm train/val.
- Tách 20% từ valid làm test.
- Stratify theo (crop, disease, severity) khi có đủ mẫu.

### 3.4. Quy trình phát triển: Baseline mới → Temporal

Phase 2 được xây dựng **hoàn toàn trên dataset Tomato/Potato** (21,608 ảnh). Luồng phát triển:

1. **Bước 04 — Baseline mới (nền tảng):** Xây dựng models dự đoán severity chỉ từ feature ảnh (F1–F4). Chứng minh hiệu quả 4 bộ feature qua ablation (Model 1A classification, Model 1B regression).

2. **Bước 05 — Temporal (phát triển từ baseline):** Kế thừa best feature set (F4) từ baseline, **thêm time_index** (proxy thời gian = severity level) vào input. Model 2A = mở rộng của baseline, không phải model độc lập.

**So sánh:** Baseline RF+F4 đạt 98.95% → Temporal RF+F4+time đạt **99.87%** (+0.92%). Chi tiết xem `PHAT_TRIEN_BASELINE_TEMPORAL.md`.

### 3.5. Mô hình và quy trình huấn luyện

**Model 1A – Severity Classification (4 lớp) — Baseline:**
- Input: F1, F2, F3 hoặc F4 (thử riêng từng bộ).
- Models: SVM (RBF, C∈{1,10,100}), RF (n_estimators=300), MLP (128–64).
- Metrics: Accuracy, F1 macro/weighted, Confusion matrix.

**Model 1B – Severity Regression — Baseline:**
- Target: severity_ratio (0.0–1.0).
- Models: Ridge, RF Regressor, MLP Regressor.
- Metrics: MAE, RMSE, R².

**Model 2A – Temporal-lite (phát triển từ baseline):**
- Input: [F4 từ baseline] + [time_index] — time_index = severity level (proxy thời gian).
- Model: RF + F4 + time_index (cùng thuật toán RF, thêm 1 feature).
- Metrics: Accuracy, F1 macro/weighted.

### 3.6. Chuẩn hóa và công cụ

- **StandardScaler** fit trên train, transform train/val/test (cho SVM, MLP).
- **Random state:** 42 để tái lặp kết quả.

---

## 4. KẾT QUẢ THỰC NGHIỆM

### 4.1. Kết quả Classification (Model 1A)

| Feature Set | Algorithm | Accuracy | F1 Macro | F1 Weighted |
|-------------|-----------|----------|----------|-------------|
| F1          | SVM       | 0.9777   | 0.9212   | 0.9774      |
| F1          | RF        | 0.9882   | 0.9470   | 0.9879      |
| F1          | MLP       | 0.9895   | 0.9394   | 0.9893      |
| F2          | SVM       | 0.9829   | 0.9233   | 0.9829      |
| F2          | RF        | 0.9869   | 0.9429   | 0.9867      |
| F2          | **MLP**   | **0.9934** | **0.9661** | **0.9933** |
| F3          | SVM       | 0.9829   | 0.9276   | 0.9826      |
| F3          | RF        | 0.9869   | 0.9565   | 0.9866      |
| F3          | MLP       | 0.9908   | 0.9367   | 0.9906      |
| F4          | SVM       | 0.9869   | 0.9364   | 0.9869      |
| F4          | RF        | 0.9895   | 0.9404   | 0.9893      |
| F4          | MLP       | 0.9908   | 0.9453   | 0.9906      |

**Model tốt nhất:** MLP + F2
- **Accuracy:** 99.34%
- **F1-macro:** 0.9661
- **F1-weighted:** 0.9933

### 4.2. Kết quả Regression (Model 1B)

| Feature Set | Algorithm | MAE     | RMSE    | R²      |
|-------------|-----------|---------|---------|---------|
| F1          | RIDGE     | 0.0638  | 0.0967  | 0.6643  |
| F1          | RF        | 0.0142  | 0.0263  | 0.9752  |
| F1          | MLP       | 0.0182  | 0.0256  | 0.9765  |
| F2          | RIDGE     | 0.0494  | 0.0775  | 0.7844  |
| F2          | RF        | **0.0079** | **0.0217** | **0.9832** |
| F2          | MLP       | 0.0198  | 0.0292  | 0.9695  |
| F3          | RIDGE     | 0.0404  | 0.0577  | 0.8806  |
| F3          | RF        | 0.0156  | 0.0323  | 0.9626  |
| F3          | MLP       | 0.0238  | 0.0323  | 0.9626  |
| F4          | RIDGE     | 0.0370  | 0.0535  | 0.8974  |
| F4          | RF        | 0.0080  | 0.0200  | 0.9857  |
| F4          | MLP       | 0.0183  | 0.0261  | 0.9755  |

**Model tốt nhất:** RF + F2 (hoặc RF + F4)
- **MAE:** 0.0079 (F2)
- **RMSE:** 0.0217 (F2)
- **R²:** 0.9832 (F2) / 0.9857 (F4)

### 4.3. Kết quả Temporal Models (Model 2A)

| Feature Set | Algorithm | Time Method | Accuracy | F1 Macro |
|-------------|-----------|-------------|----------|----------|
| F4          | RF        | severity    | **0.9987** | **0.9882** |

**Model tốt nhất:** RF + F4 + time_index (severity)
- **Accuracy:** 99.87% (tăng từ 98.95% baseline RF+F4)
- **F1-macro:** 0.9882
- **F1-weighted:** 0.9987

### 4.4. So sánh theo feature set và thuật toán

**Theo feature set (classification accuracy trung bình):**
- F4: 98.91%
- F2: 98.78%
- F3: 98.69%
- F1: 98.51%

**Theo thuật toán (classification accuracy trung bình):**
- MLP: 99.11%
- RF: 98.79%
- SVM: 98.26%

**Kết luận:** MLP cho kết quả tốt nhất trên classification; F2 (Color + Vegetation) là bộ feature hiệu quả cho cả classification và regression. Thêm time_index cải thiện accuracy lên 99.87%.

---

## 5. THẢO LUẬN

### 5.1. Vai trò của từng nhóm feature

**Color (F1):** 12 features màu sắc đã đạt accuracy ~98.8–99% với RF/MLP. Màu sắc là feature quan trọng nhất vì bệnh lá thể hiện rõ qua sự thay đổi màu (xanh → vàng, nâu, đen).

**Vegetation indices (F2):** Bổ sung VARI, NormG, ExG giúp MLP đạt accuracy cao nhất (99.34%). Các chỉ số này mô phỏng "greenness" của lá, phù hợp để phân biệt healthy vs diseased.

**Texture (F3):** GLCM + LBP đóng góp khi kết hợp với F1, nhưng F3 riêng không vượt F2. Texture hữu ích cho các bệnh có pattern đốm, hoại tử rõ ràng.

**Full (F4):** 87 features cho kết quả tốt nhưng không vượt trội so với F2. Có thể do curse of dimensionality hoặc redundancy.

### 5.2. Hiệu quả của temporal integration

Thêm time_index (severity level) vào feature vector giúp RF+F4 đạt **99.87% accuracy**, tăng ~1% so với baseline 98.95%. Điều này cho thấy khi có thông tin "thời gian" (proxy bằng severity), mô hình có thể dự đoán chính xác hơn.

### 5.3. Phân bố mất cân bằng và F1-weighted

Dataset có ~68% Severe, ~25% Healthy, chỉ ~2–4% Mild/Moderate. Mặc dù vậy, F1-weighted vẫn cao (>0.99) vì model học tốt trên lớp chiếm đa số. F1-macro (~0.97) phản ánh hiệu năng cân bằng hơn trên các lớp thiểu số.

### 5.4. Hạn chế

1. **Rule-based severity:** Phụ thuộc threshold HSV, có thể sai với ảnh background phức tạp.
2. **Dataset imbalance:** Mild/Moderate có ít mẫu, khó đánh giá recall cho các lớp này.
3. **Leaf-level vs UAV:** Ảnh leaf-level khác góc nhìn UAV canopy-level; cần xác nhận khi triển khai thực tế.

### 5.5. Liên hệ với DRL anomaly-aware

Model severity (classification/regression) có thể cung cấp:
- **State vector:** [severity_level, severity_ratio, top-k features] cho agent DRL.
- **Reward shaping:** Reward phụ thuộc severity (ví dụ: penalize khi severity cao).
- **Anomaly score:** Dùng severity_ratio hoặc probability của lớp Severe làm anomaly score.

---

## 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 6.1. Kết luận chính

1. **Model classification tốt nhất:** MLP + F2 — Accuracy 99.34%, F1-macro 0.9661.
2. **Model regression tốt nhất:** RF + F2 — MAE 0.0079, R² 0.9832.
3. **Model temporal tốt nhất:** RF + F4 + time_index — Accuracy 99.87%.
4. **Bộ feature tối ưu:** F2 (Color + Vegetation) cho classification; F2 hoặc F4 cho regression.
5. **Temporal integration:** Thêm time_index cải thiện accuracy đáng kể (99.87% vs 98.95%).

### 6.2. Đóng góp cụ thể

1. Pipeline hoàn chỉnh từ data filtering → severity labeling → feature extraction → training → evaluation.
2. Đánh giá định lượng 4 bộ feature và 3 thuật toán cho classification và regression.
3. Chứng minh hiệu quả của temporal-lite (time_index) trong severity prediction.
4. Đề xuất mô hình sẵn sàng tích hợp vào module Perception của hệ thống UAV–DRL.

### 6.3. Hướng phát triển

1. **Cải thiện severity labeling:** Sử dụng supervised segmentation (U-Net, Mask R-CNN) thay cho rule-based.
2. **Sequence modeling:** Thử LSTM/GRU với sequences giả (ảnh từ các severity khác nhau của cùng crop/disease).
3. **Mở rộng dataset:** Thêm cây trồng và bệnh khác; thu thập ảnh UAV canopy-level.
4. **Deep learning:** So sánh với CNN (ResNet, EfficientNet) trên cùng dataset.
5. **Tích hợp DRL:** Kết nối model severity với agent DRL để path planning anomaly-aware.

---

## 7. TÀI LIỆU THAM KHẢO

1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in plant science*, 7, 1419.

2. New Plant Diseases Dataset (PlantVillage) — Kaggle. https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset

3. Gitelson, A. A., Kaufman, Y. J., Stark, R., & Rundquist, D. (2002). Novel algorithms for remote estimation of vegetation fraction. *Remote sensing of Environment*, 80(1), 76-87.

4. Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. *IEEE Transactions on systems, man, and cybernetics*, (6), 610-621.

5. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE Transactions on pattern analysis and machine intelligence*, 24(7), 971-987.

6. Breiman, L. (2001). Random forests. *Machine learning*, 45(1), 5-32.

7. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine learning*, 20(3), 273-297.

8. Đề cương luận án UAV–DRL–Smart Agriculture — Tài liệu tham khảo về tổng thể nghiên cứu.

---

**Ngày hoàn thành:** Tháng 2, 2026

**Sinh viên thực hiện:**  
Vũ Thị Thanh Nhài  
Mã sinh viên: 2251162093

---

*Đồ án được thực hiện trong khuôn khổ luận án tốt nghiệp về ứng dụng UAV và Deep Reinforcement Learning trong giám sát nông trại thông minh.*
