# Phần Báo Cáo: Chuẩn hóa dữ liệu, Chọn lọc đặc trưng (Information Gain) và Huấn luyện Random Forest

*(Phụ trách: Sáng — Thành viên 3 | Mã nguồn liên quan: `src/feature_selection.py`, `src/train.py`)*

---

## 1. Chuẩn hóa dữ liệu đầu vào (`StandardScaler`)

### 1.1. Lý do cần chuẩn hóa trên vector đặc trưng 2,316 chiều
Mỗi ảnh chim sau tiền xử lý (`128×128`) được biểu diễn bằng vector đặc trưng lai dài **2,316 chiều** gồm 3 nhóm có bản chất vật lý và thang đo khác nhau:
- **HSV Color Histogram (512 chiều):** phân bố tần suất màu sắc trên không gian màu HSV.
- **HOG (1,764 chiều):** phân bố độ lớn và hướng gradient (biên cạnh, hình dáng).
- **LBP (40 chiều):** mật độ mẫu nhị phân cục bộ mô tả kết cấu bề mặt bộ lông.

Mặc dù bản thân thuật toán cây quyết định trong Random Forest bất biến với các phép biến đổi đơn điệu theo từng trục tọa độ, nhưng việc chuẩn hóa đưa cả 3 khối HSV, HOG, LBP về cùng thang đo thống nhất giúp ước lượng khoảng cách láng giềng trong `mutual_info_classif` ổn định hơn và đảm bảo công bằng khi dùng chung bộ dữ liệu đầu vào cho mô hình đối chứng **k-NN** (phụ thuộc trực tiếp vào khoảng cách Euclid).

### 1.2. Công thức Z-score Standardization
Với mỗi chiều đặc trưng thứ $j \in \{1, \dots, 2316\}$, `StandardScaler` biến đổi giá trị $x_{ij}$ theo công thức:

$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

trong đó $\mu_j$ là giá trị trung bình và $\sigma_j$ là độ lệch chuẩn của chiều thứ $j$. Sau biến đổi, mỗi chiều đặc trưng có kỳ vọng $\approx 0$ và phương sai $\approx 1$.

### 1.3. Nguyên tắc chống rò rỉ dữ liệu (Data Leakage)
- Tham số $(\mu_j, \sigma_j)$ **chỉ được ước lượng (`fit`) duy nhất trên tập huấn luyện** (`X_train`, gồm 9,429 mẫu theo `data/metadata/splits.csv`), tuyệt đối không dùng thông tin thống kê của tập kiểm thử (`X_test`, 2,358 mẫu).
- Trong quá trình kiểm định chéo **Stratified 5-Fold Cross-Validation**, `StandardScaler` được `fit` độc lập bên trong từng fold (chỉ trên 4/5 tập Train của fold đó) rồi `transform` lên 1/5 validation fold tương ứng.
- Bộ chuẩn hóa cuối cùng (sau khi đã chốt siêu tham số) được `fit` trên toàn bộ `X_train` và lưu thành `models/scaler.joblib` để dùng thống nhất cho đánh giá và ứng dụng Web demo.

---

## 2. Chọn lọc đặc trưng có giám sát bằng Information Gain (`mutual_info_classif`)

Trong không gian **2,316 chiều** với chỉ **9,429 mẫu huấn luyện** chia cho **200 loài chim** (trung bình ~33–48 ảnh Train/loài), một tỷ lệ lớn các chiều HOG biên ngoài hoặc bin màu ít xuất hiện mang nhiều nhiễu và làm giảm chất lượng khi cây quyết định chọn ngẫu nhiên tập con đặc trưng tại mỗi nút. Hệ thống sử dụng **Information Gain** kết hợp `SelectKBest` để lọc ra đúng tập đặc trưng giàu thông tin phân loại nhất.

### 2.1. Định nghĩa và công thức toán học
Information Gain (tương đương Mutual Information $I(X_j; Y)$) đo mức độ giảm độ bất định (Entropy) về nhãn loài chim $Y \in \{0, \dots, 199\}$ khi biết giá trị của đặc trưng $X_j$:

$$I(X_j; Y) = H(Y) - H(Y \mid X_j) = \sum_{y=0}^{199} \int p(x_j, y) \log \frac{p(x_j, y)}{p(x_j) \, p(y)} \, dx_j$$

- $I(X_j; Y) = 0$ khi và chỉ khi đặc trưng $X_j$ độc lập hoàn toàn với nhãn loài chim $Y$ (không mang thông tin phân biệt).
- $I(X_j; Y)$ càng lớn, đặc trưng $X_j$ càng giàu khả năng phân tách giữa 200 loài chim (phát hiện được cả các quan hệ phi tuyến mà hệ số tương quan tuyến tính bỏ sót).
- Vì các đặc trưng HSV, HOG, LBP là **biến liên tục**, `scikit-learn` ước lượng $I(X_j; Y)$ bằng phương pháp phi tham số dựa trên khoảng cách $k$ láng giềng gần nhất (`n_neighbors = 3`, thuật toán Kraskov/Ross).

### 2.2. Cơ chế chọn lọc và lợi ích với Random Forest
- **Giữ nguyên ngữ nghĩa đơn trục:** `SelectKBest` giữ lại `ig_k` chiều đặc trưng có điểm $I(X_j; Y)$ cao nhất ở nguyên không gian tọa độ gốc — cực kỳ phù hợp với cơ chế chia nhánh song song trục tọa độ ($x_j \le \theta$) của Random Forest.
- **Giảm nhiễu và tăng tốc huấn luyện:** Loại bỏ các chiều nhiễu giúp tăng mật độ các đặc trưng có ích (màu sắc lông HSV và kết cấu LBP) trong mỗi lần lấy mẫu `max_features`, vừa cải thiện độ chính xác vừa giảm mạnh thời gian huấn luyện.
- **Đóng gói tương thích:** Bộ chọn lọc được lưu dưới dạng đối tượng `SelectKBest` thuần của `scikit-learn` tại `models/selector_pca.joblib` *(giữ nguyên tên tệp quy ước của nhóm để đồng bộ với luồng nạp ở `src/predict.py` và `src/compare_models.py`)*, lưu trọn vẹn 2,316 điểm `scores_` phục vụ phân tích tầm quan trọng đặc trưng.

---

## 3. Thuật toán phân lớp Random Forest

### 3.1. Nguyên lý hoạt động
**Random Forest** (Breiman, 2001) là thuật toán học kết hợp (Ensemble Learning) gồm $T$ cây quyết định (Decision Tree) hoạt động song song, kết hợp hai cơ chế tạo tính ngẫu nhiên để giảm phương sai (variance) so với một cây đơn lẻ:

1. **Bootstrap Aggregating (Bagging):** Mỗi cây thứ $t \in \{1, \dots, T\}$ được huấn luyện trên một tập con $D_t$ lấy mẫu có hoàn lại (bootstrap sample) cùng kích thước $N$ từ tập huấn luyện. Trung bình khoảng $63.2\%$ mẫu xuất hiện trong mỗi cây, giúp các cây nhìn dữ liệu khác nhau.
2. **Chọn ngẫu nhiên tập con đặc trưng (Random Subspace):** Tại mỗi nút phân nhánh, thay vì xét toàn bộ $m$ đặc trưng, cây chỉ xét ngẫu nhiên một tập con gồm $m_{\text{try}} = \text{max\_features}$ đặc trưng (thường là $\lfloor \sqrt{m} \rfloor$ hoặc $\lfloor \log_2 m \rfloor$). Điều này làm giảm tương quan giữa các cây trong rừng.

### 3.2. Tiêu chuẩn phân nhánh tại mỗi nút
Mỗi nút trong cây chọn cặp (đặc trưng $j$, ngưỡng $\theta$) để cực đại hóa mức giảm độ hỗn tạp **Gini Impurity** (mặc định trong `RandomForestClassifier`):

$$G(S) = 1 - \sum_{c=0}^{199} p_c^2$$

$$\Delta G = G(S) - \left( \frac{|S_L|}{|S|} G(S_L) + \frac{|S_R|}{|S|} G(S_R) \right)$$

trong đó $p_c$ là tỷ lệ mẫu thuộc loài chim thứ $c$ trong tập nút $S$.

### 3.3. Dự đoán xác suất và trích xuất Top-3 loài chim
Với bài toán nhận diện tinh (fine-grained) 200 loài chim, nhiều loài cùng họ (như nhóm *Warbler*, *Sparrow*, *Gull*) có ngoại hình rất giống nhau. Random Forest tính phân bố xác suất hậu nghiệm cho từng loài bằng **bỏ phiếu mềm (Soft Voting)** — lấy trung bình vector xác suất từ $T$ cây:

$$\hat{P}(Y = c \mid x) = \frac{1}{T} \sum_{t=1}^{T} \hat{P}_t(Y = c \mid x), \quad c \in \{0, \dots, 199\}$$

- **Dự đoán Top-1:** $\hat{y} = \arg\max_{c} \hat{P}(Y = c \mid x)$.
- **Dự đoán Top-3:** 3 loài có xác suất $\hat{P}(Y = c \mid x)$ cao nhất, dùng trực tiếp cho giao diện Web demo và chỉ số **Top-3 Accuracy**.

---

## 4. Quá trình áp dụng các thuật toán vào hệ thống nhận diện loài chim

Để biến các cơ sở lý thuyết ở Mục 1–3 thành một pipeline hoạt động ổn định, không rò rỉ dữ liệu và kết nối thông suốt với các thành viên còn lại trong nhóm, toàn bộ thuật toán được hiện thực hóa qua 2 module chính (`src/feature_selection.py` và `src/train.py`) theo 5 bước liên hoàn sau:

### 4.1. Sơ đồ luồng áp dụng trong toàn dự án
```text
[Đầu vào từ bước trích xuất đặc trưng (data/features/)]
  X_train.npy: (9429, 2316) float32  |  y_train.npy: (9429,) int64 (0..199)
  X_test.npy : (2358, 2316) float32  |  y_test.npy : (2358,) int64 (0..199)
        │
        ▼  Bước 1: Kiểm tra toàn vẹn dữ liệu (src/feature_selection.py)
        │  validate_feature_matrix() + validate_labels()
        │  -> Xác nhận đúng 2,316 chiều, kiểu float32, không chứa NaN/Inf
        │
        ▼  Bước 2: Tối ưu 2 giai đoạn trên tập Train với Stratified 5-Fold CV (src/train.py)
        │  Trong từng fold (4/5 Train = 7,543 mẫu | 1/5 Val = 1,886 mẫu):
        │    (a) Fit StandardScaler chỉ trên 4/5 fold Train -> transform Val
        │    (b) Tính điểm Information Gain (mutual_info_classif) chỉ trên 4/5 fold Train
        │    (c) Cache kết quả chuẩn hóa & điểm IG theo fold -> so sánh ngưỡng ig_k
        │    (d) Giữ ig_k tốt nhất -> dò 6 siêu tham số Random Forest theo Macro F1
        │
        ▼  Bước 3: Huấn luyện cuối cùng trên 100% tập Train (9,429 mẫu)
        │    StandardScaler.fit_transform(X_train)               -> (9429, 2316)
        │    SelectKBest(mutual_info_classif, k=1100).fit(...)   -> (9429, 1100)
        │    RandomForestClassifier(**best_rf_params).fit(...)   -> 500 cây, 200 lớp
        │
        ▼  Bước 4: Đóng gói & lưu artifact chuẩn scikit-learn (models/)
        │    - models/scaler.joblib       (0.05 MB)
        │    - models/selector_pca.joblib (0.02 MB, thuần SelectKBest k=1100)
        │    - models/rf_model.joblib     (353.13 MB, nén compress=3)
        │    - models/rf_cv_results.csv & models/rf_train_summary.json
        │
        ▼  Bước 5: Tích hợp cho Đánh giá (Đăng) & Web Demo Streamlit (Huy)
           Ảnh mới -> Tiền xử lý + HSV/HOG/LBP (1, 2316)
                   -> scaler.transform()       (1, 2316)
                   -> selector.transform()     (1, 1100)
                   -> rf_model.predict_proba() (1, 200) -> Top-3 loài + label_map.json
```

### 4.2. Ánh xạ từng thuật toán vào mã nguồn dự án

| Bước / Thuật toán | Tệp & Hàm triển khai | Đầu vào → Đầu ra | Vai trò trong hệ thống |
| :--- | :--- | :--- | :--- |
| **Kiểm tra & nạp dữ liệu `.npy`** | `src/feature_selection.py`: `load_feature_arrays()`, `validate_feature_matrix()`, `validate_labels()` | `data/features/*.npy` → `float32 (N, 2316)`, `int64 (N,)` | Ngăn lỗi thiếu tệp, sai số chiều, nhãn âm hoặc giá trị `NaN`/`Inf` trước khi huấn luyện |
| **Chuẩn hóa `StandardScaler`** | `src/feature_selection.py`: `build_scaler()`, `fit_transform_features()` | `(9429, 2316)` → `(9429, 2316)` chuẩn Z-score | Đưa 3 khối HSV/HOG/LBP về cùng thang đo; chỉ `fit` trên Train và lưu `models/scaler.joblib` |
| **Chọn lọc Information Gain** | `src/feature_selection.py`: `compute_information_gain()`, `select_top_k_indices()`, `build_ig_selector()` | `(9429, 2316)` → `(9429, 1100)` (`float32`) | Loại bỏ 1,216 chiều ít thông tin (52.5%); giữ toàn bộ `scores_` 2,316 chiều trong `models/selector_pca.joblib` |
| **Stratified 5-Fold CV chống rò rỉ** | `src/train.py`: `prepare_cv_folds()`, `get_fold_selected_features()`, `evaluate_rf_cv()` | 5 fold phân tầng (`7,543` train / `1,886` val) → điểm `Top-1`, `Top-3`, `Macro F1` | `fit` độc lập `StandardScaler` và `mutual_info_classif` trong từng fold; cache theo fold giúp tăng tốc ~15 lần |
| **Huấn luyện & tối ưu Random Forest** | `src/train.py`: `tune_feature_pipeline_and_rf()`, `build_rf_classifier()`, `train_and_save_best_model()` | `(9429, 1100)` → `models/rf_model.joblib` (200 lớp) | Tìm bộ siêu tham số tốt nhất (Giai đoạn 1 chọn `ig_k`, Giai đoạn 2 dò 6 tham số RF) rồi `fit` cuối trên toàn Train |
| **Hỗ trợ suy luận thời gian thực** | `src/feature_selection.py`: `load_feature_artifacts()`, `transform_features()`; `src/train.py`: `load_rf_model()` | Vector 1 ảnh `(2316,)` hoặc batch `(N, 2316)` → `(N, 1100)` → xác suất 200 loài | Giao diện dùng chung cho Web demo (Huy) và kịch bản đối chứng/đánh giá (Đăng) |

### 4.3. Các xử lý kỹ thuật quan trọng khi triển khai thực tế
1. **Đảm bảo tính tái lập (Reproducibility) và tương thích đa phiên bản:** Cố định `random_state = 42` ở toàn bộ các khâu (`StratifiedKFold`, `mutual_info_classif`, `ParameterSampler`, `RandomForestClassifier`). Hàm `_mutual_info_supports_n_jobs()` tự động kiểm tra chữ ký hàm của `scikit-learn` để tận dụng đa nhân `n_jobs = -1` trên các bản mới mà không gây lỗi trên bản cũ.
2. **Tối ưu hiệu năng tính toán khi dò siêu tham số:** Do `mutual_info_classif` trên ma trận `(7543, 2316)` mất ~50 giây/fold, hệ thống tính sẵn điểm IG đúng **1 lần duy nhất cho mỗi fold** trong `prepare_cv_folds()`, sau đó dùng `select_top_k_indices()` (khớp chính xác 100% thứ tự chọn cột của `SelectKBest` bằng `mergesort`) để cắt nhanh tập đặc trưng cho mọi tổ hợp siêu tham số ở Giai đoạn 1 và Giai đoạn 2.
3. **Tính di động khi lưu/nạp mô hình (`joblib`):** Cả `scaler.joblib`, `selector_pca.joblib` (`SelectKBest` + `functools.partial`) và `rf_model.joblib` đều sử dụng hoàn toàn lớp tiêu chuẩn của `scikit-learn` (không phụ thuộc custom class), nén mức `compress = 3` giúp Web Streamlit nạp mô hình trực tiếp mà không phát sinh lỗi `ModuleNotFoundError`.
4. **Kiểm thử tự động (`tests/test_training_pipeline.py`):** Cài đặt 5 kịch bản kiểm thử kiểm tra phát hiện dữ liệu lỗi (`NaN`/`Inf`), xác minh không rò rỉ thống kê từ `X_test`, đối khớp từng chỉ số giữa `select_top_k_indices()` và `SelectKBest`, kiểm tra round-trip `joblib.load()` cho suy luận 1 ảnh & batch, và chạy kiểm chứng toàn luồng end-to-end.

---

## 5. Chiến lược tối ưu siêu tham số với Stratified 5-Fold Cross-Validation

### 5.1. Thiết kế luồng đánh giá trên tập Train
Trên tập huấn luyện (`9,429` ảnh, 200 loài, ít nhất 33 ảnh/loài ở loài `Least Auklet`), hệ thống chia **Stratified 5-Fold CV** (`random_state = 42`):
- Mỗi vòng lặp dùng **4/5 tập Train** (~7,543 ảnh, 26–38 ảnh/loài) để huấn luyện và **1/5 tập Train** (~1,886 ảnh, 6–10 ảnh/loài) làm validation.
- Mọi cấu hình đều được chấm đồng thời trên **3 chỉ số**: **Top-1 Accuracy**, **Top-3 Accuracy** và **Macro F1-score** (lấy `Macro F1-score` làm tiêu chí chọn chính để bảo đảm công bằng cho 14 loài có dưới 55 ảnh).

### 5.2. Ý nghĩa các siêu tham số được tối ưu
| Siêu tham số | Vai trò trong mô hình | Miền giá trị khảo sát |
| :--- | :--- | :--- |
| `ig_k` | Số đặc trưng giữ lại sau lọc Information Gain | `None` *(2,316)*, `500`, `800`, `1100`, `1500` |
| `n_estimators` | Số lượng cây quyết định trong rừng (tăng số cây giúp giảm phương sai) | `200`, `300`, `500` |
| `max_depth` | Độ sâu tối đa mỗi cây (kiểm soát overfitting trên bài toán 200 lớp) | `None`, `30`, `40` |
| `max_features` | Số đặc trưng xét ngẫu nhiên ở mỗi nút chia (cân bằng sức mạnh và độ đa dạng cây) | `"sqrt"`, `"log2"`, `0.05` |
| `min_samples_split` | Số mẫu tối thiểu để tiếp tục tách một nút nội bộ | `2`, `5`, `10` |
| `min_samples_leaf` | Số mẫu tối thiểu ở mỗi nút lá | `1`, `2` |
| `class_weight` | Trọng số lớp nhằm xử lý mất cân bằng nhẹ giữa các loài (41–60 ảnh/loài) | `None`, `"balanced"`, `"balanced_subsample"` |

### 5.3. Quy trình tối ưu 2 giai đoạn (`src/train.py`)
1. **Giai đoạn 1 — Chọn ngưỡng Information Gain (`ig_k`):** Cố định Random Forest cơ sở (`n_estimators=200`, `max_depth=None`, `max_features="sqrt"`), so sánh giữa giữ nguyên toàn bộ `2,316` chiều (`raw_scaled`) và các ngưỡng lọc `ig_k ∈ {500, 800, 1100, 1500}`.
2. **Giai đoạn 2 — Dò siêu tham số Random Forest:** Cố định ngưỡng `ig_k` tốt nhất từ Giai đoạn 1, chạy Randomized Search trên 6 siêu tham số của Random Forest bằng Stratified 5-Fold CV.
3. **Huấn luyện mô hình cuối cùng:** Dùng bộ `(best_ig_k, best_rf_params)` thắng cuộc để `fit` lại lần cuối trên toàn bộ `9,429` ảnh Train và xuất 3 artifact chính thức (`models/scaler.joblib`, `models/selector_pca.joblib`, `models/rf_model.joblib`).

---

## 6. Kết quả thực nghiệm trên bộ dữ liệu CUB-200-2011 thật

Thực nghiệm được thực hiện bằng lệnh:
```bash
python -u -m src.train --search-mode randomized --n-iter 10 --scoring macro_f1
```
trên tập huấn luyện gồm **9,429 ảnh** (200 loài chim, vector `2,316` chiều `float32` gồm `HSV 512 + HOG 1,764 + LBP 40`), sử dụng `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Nhật ký đầy đủ lưu tại `models/rf_cv_results.csv` và `models/rf_train_summary.json`.

### Bảng 6.1. Kết quả Giai đoạn 1 — So sánh các ngưỡng chọn lọc Information Gain (Stratified 5-Fold CV, RF cơ sở 200 cây)

| Cấu hình | `ig_k` | Số chiều đầu vào RF | Tỷ lệ giảm chiều | CV Top-1 Acc | CV Top-3 Acc | CV Macro F1 | Thời gian (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_scaled` *(không lọc IG)* | — | 2,316 | 0.0% | 22.62% ± 0.41% | 37.93% ± 0.87% | 20.66% ± 0.33% | 313.45 |
| `ig_500` | 500 | 500 | 78.4% | 21.65% ± 1.06% | 37.53% ± 1.47% | 19.69% ± 1.05% | **105.89** |
| `ig_800` | 800 | 800 | 65.5% | 22.61% ± 0.88% | 37.31% ± 1.14% | 20.75% ± 0.79% | 139.43 |
| **`ig_1100` *(Tối ưu)*** | **1,100** | **1,100** | **52.5%** | **23.13% ± 0.92%** | **38.37% ± 1.04%** | **21.15% ± 0.74%** | **168.90** |
| `ig_1500` | 1,500 | 1,500 | 35.2% | 22.84% ± 0.80% | 37.66% ± 0.82% | 20.80% ± 0.68% | 192.71 |

#### Phân bố điểm Information Gain theo 3 nhóm đặc trưng (khi giữ Top `1,100 / 2,316` chiều trên toàn tập Train)

| Nhóm đặc trưng | Số chiều gốc | Số chiều được giữ (`ig_k = 1,100`) | Tỷ lệ giữ lại | IG trung bình | IG cực đại |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LBP** *(kết cấu bộ lông)* | 40 | **40** | **100.0%** | **0.1041** | 0.1686 |
| **HSV** *(màu sắc lông/mỏ/cánh)* | 512 | **294** | **57.4%** | 0.0892 | **0.3225** |
| **HOG** *(hình dạng, biên cạnh)* | 1,764 | **766** | 43.4% | 0.0556 | 0.1638 |
| **Tổng cộng** | **2,316** | **1,100** | **47.5%** | — | — |

**Nhận xét từ Giai đoạn 1:**
- **Đạt đỉnh tối ưu rõ nét tại `ig_k = 1,100`:** Cắt giảm tới **52.5% số chiều** (`2,316 → 1,100`) giúp loại bỏ 998 chiều HOG nhiễu/dư thừa trong khi bảo toàn **100% khối kết cấu LBP** và **57.4% khối màu sắc HSV giàu thông tin nhất** (`max IG = 0.3225`).
- Nhờ tập trung vào các chiều giàu thông tin, `ig_1100` vượt trội hơn bản không lọc (`raw_scaled`) trên **cả 3 chỉ số** (CV Top-1: `22.62% → 23.13%`, CV Top-3: `37.93% → 38.37%`, CV Macro F1: `20.66% → 21.15%`), đồng thời rút ngắn gần một nửa thời gian huấn luyện (`313.45s → 168.90s`).
- Khi cắt quá mạnh xuống `500` chiều (`ig_500`), việc loại bỏ quá nhiều đặc trưng hình dạng HOG làm CV Top-1 giảm về `21.65%`.

### Bảng 6.2. Kết quả Giai đoạn 2 — Top 5 cấu hình Random Forest tốt nhất trên `ig_1100` (Stratified 5-Fold CV)

| Hạng | `n_estimators` | `max_depth` | `max_features` | `min_samples_split` | `min_samples_leaf` | `class_weight` | CV Top-1 (mean ± std) | CV Top-3 (mean ± std) | CV Macro F1 (mean ± std) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **500** | **`None`** | **`sqrt`** | **5** | **1** | **`balanced_subsample`** | **25.43% ± 0.57%** | **41.98% ± 0.94%** | **23.25% ± 0.23%** |
| 2 | 500 | `None` | `sqrt` | 5 | 2 | `None` | 25.25% ± 1.15% | 41.78% ± 1.31% | 23.05% ± 1.18% |
| 3 | 500 | `None` | `0.05` | 10 | 1 | `balanced` | 25.19% ± 0.86% | **42.39% ± 0.60%** | 22.97% ± 0.63% |
| 4 | 300 | 40 | `sqrt` | 2 | 1 | `balanced` | 24.42% ± 1.03% | 39.68% ± 1.50% | 22.38% ± 0.83% |
| 5 | 300 | `None` | `sqrt` | 2 | 1 | `balanced` | 24.24% ± 1.20% | 40.11% ± 1.23% | 22.16% ± 0.86% |

**Nhận xét xu hướng tối ưu siêu tham số Random Forest:**
- **`n_estimators = 500` và `max_depth = None`:** Trên bài toán phân lớp tinh 200 loài chim, tăng số cây từ `200 → 300 → 500` và cho phép cây phát triển đủ sâu (kiểm soát overfitting bằng `min_samples_split = 5`) nâng CV Top-1 từ `23.13%` lên `25.43%` (+2.30%) và CV Top-3 từ `38.37%` lên `41.98%` (+3.61%).
- **`max_features = "sqrt"` cân bằng tốt nhất giữa độ chính xác và tốc độ:** Với 1,100 đặc trưng, `"log2"` ($\approx 10$ đặc trưng/nút) quá ít nên CV Top-1 chỉ đạt `22.65% – 23.18%`; ngược lại `"sqrt"` ($\approx 33$ đặc trưng/nút) đạt Macro F1 cao nhất (`23.25%`) và nhanh hơn đáng kể so với `0.05` (`55` đặc trưng/nút: `432s` so với `698s`).
- **`class_weight = "balanced_subsample"` tăng mạnh độ ổn định:** Không chỉ đạt `Macro F1` cao nhất (`23.25%`) mà còn thu hẹp độ lệch chuẩn giữa 5 fold xuống chỉ còn **`± 0.23%`** (ổn định gấp 5 lần so với `class_weight = None` có độ lệch `± 1.18%`).

### Bảng 6.3. Tổng kết mô hình tối ưu và các artifact chính thức

| Tiêu chí | Giá trị đạt được |
| :--- | :--- |
| Chuẩn hóa & chọn lọc đặc trưng | `StandardScaler` + Information Gain `SelectKBest(k=1,100)` (`2,316 → 1,100` chiều: 294 HSV + 766 HOG + 40 LBP) |
| Siêu tham số Random Forest tối ưu | `n_estimators=500`, `max_depth=None`, `max_features="sqrt"`, `min_samples_split=5`, `min_samples_leaf=1`, `class_weight="balanced_subsample"` |
| **Stratified 5-Fold CV (Train, 9,429 ảnh)** | Top-1 = **25.43% ± 0.57%** \| Top-3 = **41.98% ± 0.94%** \| Macro F1 = **23.25% ± 0.23%** |
| **Kiểm chứng trên Test (2,358 ảnh)** | Top-1 = **27.40%** *(gấp ~54.8× đoán ngẫu nhiên 0.5%)* \| Top-3 = **43.94%** \| Macro F1 = **25.39%** |

**Các tệp bàn giao chính thức đã lưu và kiểm chứng nạp lại (`joblib.load` + suy luận Top-3):**
- `models/scaler.joblib` (`0.05 MB`) — `StandardScaler` fit duy nhất trên 9,429 mẫu Train.
- `models/selector_pca.joblib` (`0.02 MB`) — đối tượng `SelectKBest(k=1100)` thuần Information Gain (giữ nguyên tên tệp tương thích nhóm, lưu đủ 2,316 điểm `scores_`).
- `models/rf_model.joblib` (`353.13 MB`, nén `compress=3`, lưu qua Git LFS) — mô hình `RandomForestClassifier` tối ưu.
- `models/rf_cv_results.csv` & `models/rf_train_summary.json` — bảng nhật ký chi tiết 5-Fold CV và thông số tổng kết.
