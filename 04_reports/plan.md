

# PROMPT CHI TIẾT CHO NHÁNH 06 - PERCEPTION-FUSION THỜI GIAN (SEVERITY-BASED)

## NGỮ CẢNH DỰ ÁN

- **Đồ án:** Nhánh 06 thuộc luận án UAV – DRL – Smart Agriculture
- **Mục tiêu chính:** Xây dựng mô hình Perception có yếu tố thời gian (temporal-lite) để dự đoán mức độ bệnh (severity) trên lá cây, phục vụ perception/state cho DRL anomaly-aware
- **Dataset:** New Plant Diseases Dataset (PlantVillage) từ Kaggle - ~87,000 ảnh, 38 lớp (14 loại cây, nhiều bệnh + healthy)
- **Điểm khác biệt với Nhánh 02:** 
  - Nhánh 02 đã làm feature extraction + classification trên tea leaf disease (4 lớp cố định)
  - Nhánh 06 thêm yếu tố **severity (mức độ bệnh) như proxy cho thời gian**, mô hình hóa diễn biến bệnh theo ordinal stages

***

## YÊU CẦU TRIỂN KHAI

### PHẦN 1 – CHUẨN BỊ & LỌC DỮ LIỆU

#### 1.1. Tải và tổ chức dataset

**Input:** New Plant Diseases Dataset (đã tải, chưa giải nén hoặc chưa tổ chức)

**Công việc:**

1. Giải nén dataset vào thư mục `data/raw/`
2. Cấu trúc thư mục gốc:
   ```
   data/raw/New Plant Diseases Dataset/
     train/
       Tomato___Early_blight/
       Tomato___Late_blight/
       Tomato___healthy/
       Pepper,_bell___Bacterial_spot/
       ...
     valid/
       ...
   ```

3. **Lọc subset cho Nhánh 06** - chọn 2 cây × 2-3 bệnh có nhiều ảnh:
   - **Lựa chọn đề xuất:**
     - **Tomato**: Early_blight, Late_blight, Septoria_leaf_spot, healthy
     - **Potato**: Early_blight, Late_blight, healthy
   
4. Sao chép/symlink các thư mục đã chọn vào:
   ```
   data/filtered/
     Tomato___Early_blight/
     Tomato___Late_blight/
     Tomato___Septoria_leaf_spot/
     Tomato___healthy/
     Potato___Early_blight/
     Potato___Late_blight/
     Potato___healthy/
   ```

**Output:**
- File `data/filtered_images_index.csv` với các cột:
  ```
  image_path, crop, disease, original_label, split (train/valid)
  ```

#### 1.2. Xây dựng severity labels (mức độ bệnh)

**Mục tiêu:** Gán mỗi ảnh một giá trị severity ∈ {0, 1, 2, 3}
- 0 = healthy
- 1 = mild (nhẹ, <15% diện tích tổn thương)
- 2 = moderate (trung bình, 15-40%)
- 3 = severe (nặng, >40%)

**Phương pháp tự động (rule-based segmentation):**

1. **Tiền xử lý ảnh:**
   - Resize về 256×256 (nếu cần)
   - Convert RGB → HSV

2. **Segmentation vùng bệnh:**
   - Định nghĩa threshold cho "vùng lá xanh khỏe" vs "vùng bệnh" (nâu/đen/vàng):
     ```python
     # Ví dụ HSV threshold cho lá khỏe (xanh)
     lower_green = (25, 40, 40)
     upper_green = (85, 255, 255)
     healthy_mask = cv2.inRange(hsv, lower_green, upper_green)
     
     # Vùng không phải xanh = vùng nghi ngờ bệnh + nền
     disease_candidate = ~healthy_mask
     ```

3. **Loại bỏ background (nền trắng/đen):**
   - Threshold value channel (V < 30 hoặc V > 240 là nền)
   - Hoặc dùng GrabCut/morphological operations để tách lá khỏi nền

4. **Tính severity ratio:**
   ```python
   total_leaf_pixels = np.sum(leaf_mask)  # Tổng pixel lá (không tính nền)
   disease_pixels = np.sum(disease_mask & leaf_mask)
   severity_ratio = disease_pixels / (total_leaf_pixels + 1e-6)
   ```

5. **Mapping severity_ratio → severity level:**
   ```python
   if image_label == "healthy":
       severity = 0
   elif severity_ratio < 0.15:
       severity = 1
   elif severity_ratio < 0.40:
       severity = 2
   else:
       severity = 3
   ```

6. **Kiểm tra thủ công:**
   - Visualize ~20 ảnh/mỗi severity level để kiểm tra threshold có hợp lý
   - Chỉnh lại threshold nếu cần

**Output:**
- File `data/severity_labels.csv`:
  ```
  image_path, crop, disease, severity, severity_ratio
  ```

***

### PHẦN 2 – TRÍCH XUẤT FEATURE

**Tái sử dụng pipeline Nhánh 02** (đã làm trên tea leaf disease)

#### 2.1. Feature groups (giống Nhánh 02)

**F1 - Color features:**
- RGB mean, std (6 features)
- HSV mean, std (6 features)

**F2 - Vegetation-like indices (RGB-based):**
- VARI = (G - R) / (G + R - B + ε)
- Normalized Green = G / (R + G + B + ε)
- ExG (Excess Green) = 2G - R - B
- Statistics: mean, std, p10, p90 (4 stats × 3 indices = 12 features)

**F3 - Texture features:**
- **GLCM** (grayscale):
  - Distance:, Angles: [0°, 45°, 90°, 135°] [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/collection_f081c3fa-6322-4a9b-a9b6-f5562245f76c/ee60058b-2136-431f-878a-bfe2d9a9b390/1.-De-cuong-LATS_TaChiHieu_DIEU-HUONG-UAV-VOI-HOC-SAU-TANG-CUONG-UNG-DUNG-TRONG-GIAM-SAT-NONG-TRAI-CHE.docx)
  - Properties: contrast, homogeneity, energy, correlation
  - Output: 4 features (averaged over angles)
- **LBP** (Local Binary Pattern):
  - P=8, R=1, uniform pattern
  - Histogram: 59 bins (for uniform LBP)
  - Normalize histogram → 59 features

**Total feature dimension:**
- F1: 12
- F2: 12
- F3: 12 + 4 + 59 = 75
- **F4 (Full)**: 12 + 12 + 75 = 99 features

#### 2.2. Feature extraction script

**Input:** `data/severity_labels.csv`

**Process:**
1. Đọc từng ảnh từ `image_path`
2. Tính toán F1, F2, F3 theo định nghĩa trên
3. Lưu kết quả

**Output:**
- File `data/leaf_features_with_severity.csv`:
  ```
  image_path, crop, disease, severity, severity_ratio, split,
  f1_mean_R, f1_mean_G, ..., f3_lbp_bin_58
  ```

***

### PHẦN 3 – MÔ HÌNH HÓA & HUẤN LUYỆN

#### 3.1. Chia train/validation/test

**Chiến lược:**
- Dùng split gốc từ dataset (train/valid) làm train/val
- Tách 20% từ valid làm test
- Đảm bảo stratify theo (crop, disease, severity)

**Output:**
- Thêm cột `final_split` vào `leaf_features_with_severity.csv`: {train, val, test}

#### 3.2. Chuẩn hóa features

- Fit `StandardScaler` trên tập train
- Transform train/val/test
- Lưu scaler: `models/feature_scaler.pkl`

#### 3.3. Baseline models (không dùng thời gian)

**Model 1A - Severity Classification (4 classes: 0,1,2,3)**

- **Input:** Feature groups F1, F2, F3, F4 (thử riêng từng bộ)
- **Models:**
  - SVM (kernel RBF, C ∈ {1,10,100})
  - Random Forest (n_estimators=300, max_depth=None)
  - MLP (hidden_layers=(128,64), activation=relu)

- **Metrics:**
  - Accuracy
  - F1-score macro/weighted
  - Confusion matrix (4×4)
  - Per-class Precision/Recall

**Model 1B - Severity Regression (continuous severity_ratio)**

- **Target:** `severity_ratio` (0.0 – 1.0)
- **Models:**
  - Ridge Regression
  - Random Forest Regressor
  - MLP Regressor

- **Metrics:**
  - MAE (Mean Absolute Error)
  - RMSE
  - R²

#### 3.4. Temporal-lite models (có yếu tố "thời gian")

**Model 2A - Severity + Time Index as Feature**

- **Ý tưởng:** Thêm `time_index` như một feature bổ sung
- **Cách tạo time_index:**
  ```python
  # Option 1: time_index = severity (0,1,2,3)
  # Option 2: time_index = normalized severity_ratio
  # Option 3: random jitter để mô phỏng "ngày trong chu kỳ bệnh"
  ```

- **Input:** `[F1/F2/F3/F4, time_index]` → dimension = d+1
- **Models:** SVM, RF, MLP (giống Model 1A)
- **Mục tiêu:** So sánh với Model 1A để xem thêm time_index có cải thiện không

**Model 2B - Sequence Modeling (optional, nâng cao)**

- **Tạo sequences giả:**
  1. Với mỗi (crop, disease) có severity 0,1,2,3:
  2. Lấy ngẫu nhiên 1 ảnh từ mỗi severity → tạo sequence (x₀, x₁, x₂, x₃)
  3. Hoặc nếu thiếu severity nào, dùng chiến lược:
     - Lấy ảnh gần nhất (có severity gần)
     - Hoặc bỏ qua sequence đó

- **Model architecture:**
  ```
  Input: sequence of feature vectors [T × D]
    T = sequence length (3-4)
    D = feature dimension (F4 = 99)
  
  LSTM/GRU:
    - 1 layer, hidden_size = 64
    - output: hidden state at last timestep
  
  Dense head:
    - FC(64 → 32) + ReLU
    - FC(32 → 4) for classification
    OR
    - FC(32 → 1) for regression
  ```

- **Task:**
  - Classification: predict disease type hoặc final severity
  - Regression: predict final severity_ratio

- **Metrics:** tương tự Model 1A/1B

***

### PHẦN 4 – ĐÁNH GIÁ & PHÂN TÍCH

#### 4.1. So sánh models

**Tạo bảng tổng hợp:**

| Model Type | Feature Set | Time-aware? | Accuracy | F1 Macro | MAE (if regression) |
|-----------|-------------|-------------|----------|----------|---------------------|
| SVM       | F1          | No          | ...      | ...      | -                   |
| SVM       | F3          | No          | ...      | ...      | -                   |
| SVM       | F4          | No          | ...      | ...      | -                   |
| SVM       | F4+time     | Yes         | ...      | ...      | -                   |
| RF        | F4          | No          | ...      | ...      | -                   |
| RF        | F4+time     | Yes         | ...      | ...      | -                   |
| LSTM      | F4 seq      | Yes         | ...      | ...      | -                   |

#### 4.2. Phân tích feature importance

- Với RF: xuất `feature_importances_`
- Top-10 features quan trọng nhất
- Phân tích: texture (GLCM/LBP) vs color vs vegetation indices

#### 4.3. Confusion matrix & error analysis

- Plot confusion matrix cho model tốt nhất
- Phân tích:
  - Lớp severity nào dễ nhầm lẫn (1 vs 2)?
  - Loại bệnh nào khó phân biệt severity?

#### 4.4. Visualization

1. **t-SNE/UMAP của feature space (F4):**
   - Màu theo severity level
   - Quan sát xem các severity có phân cụm rõ không

2. **Severity distribution:**
   - Histogram severity theo crop/disease

3. **Sample predictions:**
   - Chọn 3-5 ảnh mỗi severity, hiển thị:
     - Ảnh gốc + severity mask
     - True severity vs Predicted severity
     - Feature values quan trọng

***

### PHẦN 5 – KẾT QUẢ & BÁO CÁO

#### 5.1. Sản phẩm cuối cần có

1. **Code & scripts:**
   - `01_data_filtering.py` - lọc dataset
   - `02_severity_labeling.py` - gán severity
   - `03_feature_extraction.py` - trích feature
   - `04_train_baseline.py` - train Model 1A/1B
   - `05_train_temporal.py` - train Model 2A/2B
   - `06_evaluation.py` - đánh giá & visualization

2. **Data artifacts:**
   - `data/filtered_images_index.csv`
   - `data/severity_labels.csv`
   - `data/leaf_features_with_severity.csv`

3. **Model artifacts:**
   - `models/feature_scaler.pkl`
   - `models/svm_f4_best.pkl`
   - `models/rf_f4_time_best.pkl`
   - `models/lstm_severity.pth` (if applicable)

4. **Results:**
   - `results/comparison_table.csv`
   - `results/confusion_matrices/`
   - `results/feature_importance.png`
   - `results/tsne_severity.png`

5. **Báo cáo (Markdown hoặc Jupyter Notebook):**
   - Tóm tắt pipeline
   - Bảng kết quả chính
   - Phân tích và kết luận

#### 5.2. Key findings cần trả lời

1. **Severity labeling có hợp lý không?**
   - Phân bố severity có cân đối không?
   - Visual check: ảnh severity 3 có thực sự nặng hơn severity 1?

2. **Feature nào quan trọng nhất cho severity prediction?**
   - Texture > Color?
   - Vegetation indices có đóng góp không?

3. **Thêm time_index có cải thiện không?**
   - Model 2A (F4+time) vs Model 1A (F4 only)
   - Nếu có: mức cải thiện (% accuracy/F1)

4. **Sequence modeling (LSTM) có ý nghĩa không?**
   - LSTM vs MLP trên cùng data
   - Giải thích: LSTM học được temporal pattern gì?

***

## CHI TIẾT KỸ THUẬT BỔ SUNG

### A. Severity segmentation - Pseudo-code chi tiết

```python
import cv2
import numpy as np

def compute_severity(image_path, label_name):
    # 1. Load image
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # 2. Segment healthy leaf (green)
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(img_hsv, lower_green, upper_green)
    
    # 3. Remove background
    # Background = very dark (V<30) or very bright (V>240)
    v_channel = img_hsv[:,:,2]
    background_mask = (v_channel < 30) | (v_channel > 240)
    
    # 4. Leaf mask = not background
    leaf_mask = ~background_mask
    
    # 5. Disease mask = leaf but not green
    disease_mask = leaf_mask & (~green_mask)
    
    # 6. Apply morphological operations to clean noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    disease_mask = cv2.morphologyEx(disease_mask.astype(np.uint8), 
                                     cv2.MORPH_OPEN, kernel)
    
    # 7. Compute ratio
    total_leaf = np.sum(leaf_mask)
    disease_area = np.sum(disease_mask)
    severity_ratio = disease_area / (total_leaf + 1e-6)
    
    # 8. Map to severity level
    if "healthy" in label_name.lower():
        severity_level = 0
    elif severity_ratio < 0.15:
        severity_level = 1
    elif severity_ratio < 0.40:
        severity_level = 2
    else:
        severity_level = 3
    
    return severity_level, severity_ratio, disease_mask
```

### B. Feature extraction - Code structure

```python
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
import numpy as np
import cv2

def extract_color_features(img_rgb):
    """F1: Color statistics"""
    features = {}
    # RGB
    for i, c in enumerate(['R','G','B']):
        features[f'mean_{c}'] = np.mean(img_rgb[:,:,i])
        features[f'std_{c}'] = np.std(img_rgb[:,:,i])
    
    # HSV
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    for i, c in enumerate(['H','S','V']):
        features[f'mean_{c}'] = np.mean(img_hsv[:,:,i])
        features[f'std_{c}'] = np.std(img_hsv[:,:,i])
    
    return features

def extract_vegetation_indices(img_rgb):
    """F2: Vegetation-like indices"""
    R, G, B = img_rgb[:,:,0], img_rgb[:,:,1], img_rgb[:,:,2]
    epsilon = 1e-6
    
    # VARI
    vari = (G - R) / (G + R - B + epsilon)
    
    # Normalized Green
    total = R + G + B + epsilon
    norm_g = G / total
    
    # ExG
    exg = 2*G - R - B
    
    features = {}
    for name, index in [('VARI', vari), ('NormG', norm_g), ('ExG', exg)]:
        features[f'{name}_mean'] = np.mean(index)
        features[f'{name}_std'] = np.std(index)
        features[f'{name}_p10'] = np.percentile(index, 10)
        features[f'{name}_p90'] = np.percentile(index, 90)
    
    return features

def extract_texture_features(img_rgb):
    """F3: GLCM + LBP"""
    # Convert to grayscale
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    
    # Quantize to reduce levels (for GLCM stability)
    gray_quantized = (gray / 16).astype(np.uint8)  # 16 levels
    
    # GLCM
    distances =  [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/collection_f081c3fa-6322-4a9b-a9b6-f5562245f76c/ee60058b-2136-431f-878a-bfe2d9a9b390/1.-De-cuong-LATS_TaChiHieu_DIEU-HUONG-UAV-VOI-HOC-SAU-TANG-CUONG-UNG-DUNG-TRONG-GIAM-SAT-NONG-TRAI-CHE.docx)
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(gray_quantized, distances, angles, 
                        levels=16, symmetric=True, normed=True)
    
    features = {}
    for prop in ['contrast', 'homogeneity', 'energy', 'correlation']:
        # Average over angles
        values = graycoprops(glcm, prop)[0, :]
        features[f'glcm_{prop}'] = np.mean(values)
    
    # LBP
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=59, range=(0, 59))
    hist = hist.astype(float) / (hist.sum() + 1e-6)  # Normalize
    
    for i, val in enumerate(hist):
        features[f'lbp_bin_{i}'] = val
    
    return features

def extract_all_features(image_path):
    """Combine F1+F2+F3"""
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    features = {}
    features.update(extract_color_features(img_rgb))
    features.update(extract_vegetation_indices(img_rgb))
    features.update(extract_texture_features(img_rgb))
    
    return features
```

### C. Model training - Skeleton code

```python
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
import joblib

def train_baseline_severity_classifier(X_train, y_train, X_val, y_val, 
                                       model_type='svm'):
    """
    Model 1A: Severity classification without time
    """
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    if model_type == 'svm':
        param_grid = {
            'C': [1, 10, 100],
            'gamma': ['scale', 0.001, 0.01]
        }
        model = GridSearchCV(SVC(kernel='rbf', random_state=42), 
                            param_grid, cv=3, scoring='f1_macro')
    
    elif model_type == 'rf':
        model = RandomForestClassifier(n_estimators=300, 
                                       max_depth=None,
                                       random_state=42)
    
    elif model_type == 'mlp':
        model = MLPClassifier(hidden_layer_sizes=(128, 64),
                             activation='relu',
                             max_iter=200,
                             random_state=42)
    
    # Train
    model.fit(X_train_scaled, y_train)
    
    # Evaluate on validation
    y_pred = model.predict(X_val_scaled)
    from sklearn.metrics import accuracy_score, f1_score
    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred, average='macro')
    
    print(f"{model_type.upper()} - Val Accuracy: {acc:.4f}, F1: {f1:.4f}")
    
    return model, scaler

def train_temporal_model(X_train, y_train, X_val, y_val, 
                         time_indices_train, time_indices_val):
    """
    Model 2A: Add time_index as feature
    """
    # Concatenate time_index to features
    X_train_time = np.column_stack([X_train, time_indices_train])
    X_val_time = np.column_stack([X_val, time_indices_val])
    
    # Train SVM/RF as before
    model, scaler = train_baseline_severity_classifier(
        X_train_time, y_train, X_val_time, y_val, model_type='rf'
    )
    
    return model, scaler
```

### D. Sequence modeling (LSTM) - PyTorch skeleton

```python
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class SequenceDataset(Dataset):
    def __init__(self, sequences, labels):
        """
        sequences: list of numpy arrays, shape (T, D)
        labels: list of labels
        """
        self.sequences = sequences
        self.labels = labels
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = torch.FloatTensor(self.sequences[idx])
        label = torch.LongTensor([self.labels[idx]])
        return seq, label

class SeverityLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=4):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        _, (h_n, _) = self.lstm(x)  # h_n: (1, batch, hidden_dim)
        h_last = h_n.squeeze(0)
        out = self.fc(h_last)
        return out

def train_lstm_model(train_sequences, train_labels, 
                     val_sequences, val_labels, 
                     input_dim, epochs=50):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Datasets
    train_dataset = SequenceDataset(train_sequences, train_labels)
    val_dataset = SequenceDataset(val_sequences, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Model
    model = SeverityLSTM(input_dim=input_dim).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    for epoch in range(epochs):
        model.train()
        for seqs, labels in train_loader:
            seqs, labels = seqs.to(device), labels.to(device).squeeze()
            
            optimizer.zero_grad()
            outputs = model(seqs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for seqs, labels in val_loader:
                seqs, labels = seqs.to(device), labels.to(device).squeeze()
                outputs = model(seqs)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = correct / total
        print(f"Epoch {epoch+1}/{epochs}, Val Accuracy: {val_acc:.4f}")
    
    return model
```

***

