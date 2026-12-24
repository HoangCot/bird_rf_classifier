# Phần Báo Cáo: Chuẩn hóa dữ liệu, Chọn lọc/Giảm chiều đặc trưng (IG – PCA) và Huấn luyện Random Forest

*(Phụ trách: Sáng — Thành viên 3 | Mã nguồn liên quan: `src/feature_selection.py`, `src/train.py`)*

---

## 1. Chuẩn hóa dữ liệu đầu vào (`StandardScaler`)

### 1.1. Lý do cần chuẩn hóa trên vector đặc trưng 2,316 chiều
Mỗi ảnh chim sau tiền xử lý (`128×128`) được biểu diễn bằng vector đặc trưng lai dài **2,316 chiều** gồm 3 nhóm có bản chất vật lý và thang đo khác nhau:
- **HSV Color Histogram (512 chiều):** phân bố tần suất màu sắc trên không gian màu HSV.
- **HOG (1,764 chiều):** phân bố độ lớn và hướng gradient (biên cạnh, hình dáng).
- **LBP (40 chiều):** mật độ mẫu nhị phân cục bộ mô tả kết cấu bề mặt bộ lông.

Mặc dù bản thân thuật toán cây quyết định trong Random Forest bất biến với các phép biến đổi đơn điệu theo từng trục tọa độ, nhưng trong hệ thống này vector đặc trưng còn đi qua **PCA** (tính ma trận hiệp phương sai theo phương sai từng chiều) và được dùng chung cho mô hình đối chứng **k-NN** (tính khoảng cách Euclid). Nếu không chuẩn hóa thang đo, các chiều có phương sai lớn sẽ chi phối hoàn toàn các thành phần chính đầu tiên của PCA.

### 1.2. Công thức Z-score Standardization
Với mỗi chiều đặc trưng thứ $j \in \{1, \dots, 2316\}$, `StandardScaler` biến đổi giá trị $x_{ij}$ theo công thức:

$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

trong đó $\mu_j$ là giá trị trung bình và $\sigma_j$ là độ lệch chuẩn của chiều thứ $j$. Sau biến đổi, mỗi chiều đặc trưng có kỳ vọng $\approx 0$ và phương sai $\approx 1$.

### 1.3. Nguyên tắc chống rò rỉ dữ liệu (Data Leakage)
- Tham số $(\mu_j, \sigma_j)$ **chỉ được ước lượng (`fit`) duy nhất trên tập huấn luyện** (`X_train`, gồm 9,429 mẫu theo `data/metadata/splits.csv`), tuyệt đối không dùng thông tin thống kê của tập kiểm thử (`X_test`, 2,358 mẫu).
- Trong quá trình kiểm định chéo **Stratified 5-Fold Cross-Validation**, `StandardScaler` được `fit` độc lập bên trong từng fold (chỉ trên 4/5 tập Train của fold đó) rồi `transform` lên 1/5 validation fold tương ứng.
- Bộ chuẩn hóa cuối cùng (sau khi đã chốt siêu tham số) được `fit` trên toàn bộ `X_train` và lưu thành `models/scaler.joblib` để dùng thống nhất cho đánh giá và ứng dụng Web demo.

---

## 2. Chọn lọc đặc trưng bằng Information Gain và Giảm chiều bằng PCA

Trong không gian **2,316 chiều** với chỉ **9,429 mẫu huấn luyện** chia đều cho **200 loài chim** (trung bình ~33–48 ảnh Train/loài), dữ liệu chịu ảnh hưởng của hiện tượng đa cộng tuyến (các ô HOG và các bin HSV lân cận tương quan mạnh) và chiều nhiễu từ phông nền còn sót lại. Hệ thống áp dụng kết hợp tuần tự **Information Gain → PCA** và đóng gói thành một `sklearn.pipeline.Pipeline` duy nhất lưu tại `models/selector_pca.joblib`.

### 2.1. Chọn lọc đặc trưng có giám sát bằng Information Gain (`mutual_info_classif`)
Information Gain (tương đương Mutual Information $I(X_j; Y)$) đo mức độ giảm độ bất định (Entropy) về nhãn loài chim $Y \in \{0, \dots, 199\}$ khi biết giá trị của đặc trưng $X_j$:

$$I(X_j; Y) = H(Y) - H(Y \mid X_j) = \sum_{y=0}^{199} \int p(x_j, y) \log \frac{p(x_j, y)}{p(x_j) \, p(y)} \, dx_j$$

- $I(X_j; Y) = 0$ khi và chỉ khi đặc trưng $X_j$ độc lập hoàn toàn với nhãn loài chim $Y$ (không mang thông tin phân biệt).
- $I(X_j; Y)$ càng lớn, đặc trưng $X_j$ càng giàu khả năng phân tách giữa 200 loài chim (kể cả quan hệ phi tuyến mà hệ số tương quan tuyến tính không phát hiện được).
- Vì các đặc trưng HSV, HOG, LBP là **biến liên tục**, `scikit-learn` ước lượng $I(X_j; Y)$ bằng phương pháp phi tham số dựa trên khoảng cách $k$ láng giềng gần nhất (`n_neighbors = 3`, thuật toán Kraskov/Ross).
- **Cơ chế chọn:** Giữ lại `ig_k` đặc trưng có điểm $I(X_j; Y)$ cao nhất (dùng `SelectKBest`), loại bỏ sớm các chiều nhiễu trước khi đưa vào PCA. Đồng thời, toàn bộ 2,316 điểm `scores_` được lưu lại trong `selector_pca.joblib` phục vụ phân tích tầm quan trọng đặc trưng theo từng nhóm HSV/HOG/LBP.

### 2.2. Giảm chiều không giám sát bằng PCA (Principal Component Analysis)
Sau khi lọc còn $k$ đặc trưng giàu thông tin nhất, dữ liệu vẫn còn tương quan mạnh giữa các chiều. **PCA** tìm phép chiếu tuyến tính trực giao từ $\mathbb{R}^k$ sang không gian con $\mathbb{R}^m$ ($m \ll k$) sao cho bảo toàn tối đa tổng phương sai của dữ liệu:

1. Tính ma trận hiệp phương sai của dữ liệu đã chuẩn hóa $Z \in \mathbb{R}^{N \times k}$:
   $$\Sigma = \frac{1}{N - 1} Z^\top Z$$
2. Phân rã trị riêng (hoặc phân rã SVD của $Z$): $\Sigma v_r = \lambda_r v_r$ với $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_k \ge 0$.
3. Chọn $m$ vector riêng đầu tiên $V_m = [v_1, \dots, v_m]$ sao cho tỷ lệ phương sai giải thích tích lũy đạt ngưỡng mục tiêu (ví dụ 90% hoặc 95%):
   $$\frac{\sum_{r=1}^{m} \lambda_r}{\sum_{r=1}^{k} \lambda_r} \ge \tau \quad (\tau \in \{0.90, 0.95\})$$
4. Chiếu dữ liệu sang không gian mới: $Z_{\text{PCA}} = Z \, V_m$.

### 2.3. Lợi ích của kiến trúc kết hợp `StandardScaler → IG → PCA`
- **Bổ trợ có giám sát + không giám sát:** PCA thuần túy không biết nhãn lớp $Y$, nên có thể ưu tiên giữ chiều có phương sai lớn nhưng chỉ là nhiễu nền; lọc bằng **IG trước** đảm bảo PCA chỉ nén trên tập đặc trưng có liên hệ với nhãn 200 loài chim.
- **Giảm mạnh chi phí tính toán và overfitting:** Nén từ 2,316 chiều xuống vài trăm thành phần trực giao giúp cây quyết định trong Random Forest tìm ngưỡng phân nhánh nhanh hơn và ổn định hơn.
- **Tương thích suy luận:** Vì `models/selector_pca.joblib` được lưu dưới dạng `Pipeline([("ig", SelectKBest), ("pca", PCA)])` thuần của `scikit-learn`, luồng dự đoán thời gian thực trên Web chỉ cần gọi tuần tự `scaler.transform(x)` → `selector_pca.transform(x)` → `rf_model.predict_proba(x)`.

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

## 4. Quá trình tối ưu siêu tham số với Stratified 5-Fold Cross-Validation

### 4.1. Thiết kế luồng đánh giá chống rò rỉ dữ liệu
Trên tập huấn luyện (`9,429` ảnh, 200 loài, ít nhất 33 ảnh/loài ở loài `Least Auklet`), hệ thống chia **Stratified 5-Fold CV** (`random_state = 42`):
- Mỗi vòng lặp dùng **4/5 tập Train** (~7,543 ảnh, 26–38 ảnh/loài) để huấn luyện và **1/5 tập Train** (~1,886 ảnh, 6–10 ảnh/loài) làm validation.
- `StandardScaler`, `mutual_info_classif` và `PCA` đều được `fit` hoàn toàn bên trong 4/5 tập train của từng fold (và cache theo fold để tăng tốc gấp ~20 lần mà không thay đổi kết quả toán học).
- Mọi cấu hình đều được theo dõi đồng thời trên **3 chỉ số**: **Top-1 Accuracy**, **Top-3 Accuracy** và **Macro F1-score** (lấy `Macro F1-score` làm tiêu chí chọn chính để không bỏ rơi 14 loài có dưới 55 ảnh).

### 4.2. Ý nghĩa các siêu tham số được tối ưu
| Siêu tham số | Vai trò trong mô hình | Miền giá trị khảo sát |
| :--- | :--- | :--- |
| `ig_k` | Số đặc trưng giữ lại sau lọc Information Gain | `None`, `1000`, `1200`, `1500` |
| `pca_n_components` | Ngưỡng phương sai tích lũy hoặc số thành phần chính PCA | `None`, `0.90`, `0.95`, `256` |
| `n_estimators` | Số lượng cây quyết định trong rừng (càng nhiều càng giảm phương sai, tăng thời gian suy luận) | `200`, `300`, `500` |
| `max_depth` | Độ sâu tối đa mỗi cây (kiểm soát overfitting trên bài toán 200 lớp) | `None`, `20`, `30`, `40` |
| `max_features` | Số đặc trưng xét ngẫu nhiên ở mỗi nút chia (cân bằng giữa độ chính xác từng cây và độ đa dạng giữa các cây) | `"sqrt"`, `"log2"`, `0.1` |
| `min_samples_split` | Số mẫu tối thiểu để tiếp tục tách một nút nội bộ | `2`, `5`, `10` |
| `min_samples_leaf` | Số mẫu tối thiểu ở mỗi nút lá | `1`, `2` |
| `class_weight` | Trọng số lớp nhằm xử lý mất cân bằng nhẹ giữa các loài (41–60 ảnh/loài) | `None`, `"balanced"`, `"balanced_subsample"` |

### 4.3. Quy trình tối ưu 2 giai đoạn (`src/train.py`)
Do tích Đề-các toàn bộ không gian siêu tham số rất lớn, quá trình tìm kiếm được tách thành **2 giai đoạn có kiểm soát**:
1. **Giai đoạn 1 — Tối ưu pipeline chọn lọc & giảm chiều (`IG + PCA`):** Cố định Random Forest cơ sở (`n_estimators=200`, `max_depth=None`, `max_features="sqrt"`), đánh giá 7 phương án từ không giảm chiều (`raw_scaled`), chỉ IG, chỉ PCA đến các tổ hợp `IG + PCA` để chọn cấu hình đặc trưng tốt nhất.
2. **Giai đoạn 2 — Tối ưu siêu tham số Random Forest:** Cố định cấu hình `IG + PCA` tốt nhất từ Giai đoạn 1, chạy Randomized/Grid Search trên 6 siêu tham số của Random Forest bằng Stratified 5-Fold CV.
3. **Huấn luyện mô hình cuối cùng:** Dùng bộ `(ig_k, pca_n_components, best_rf_params)` thắng cuộc để `fit` lại lần cuối trên toàn bộ `9,429` ảnh Train và xuất 3 artifact chính thức (`models/scaler.joblib`, `models/selector_pca.joblib`, `models/rf_model.joblib`).

---

## 5. Khung bảng kết quả thực nghiệm *(Điền sau khi chạy `python -m src.train` trên dữ liệu thật)*

> **Hướng dẫn điền nhanh:** Sau khi Huân xuất 4 tệp `.npy` vào `data/features/`, chạy lệnh:
> ```bash
> python -m src.train --search-mode randomized --n-iter 20 --scoring macro_f1
> ```
> Toàn bộ số liệu dưới đây sẽ được sinh tự động trong `models/rf_cv_results.csv` và `models/rf_train_summary.json`.

### Bảng 5.1. Kết quả Giai đoạn 1 — So sánh các phương án chọn lọc / giảm chiều (Stratified 5-Fold CV)

| Cấu hình | `ig_k` | `pca_n_components` | Số chiều sau biến đổi | Phương sai PCA (%) | CV Top-1 Acc | CV Top-3 Acc | CV Macro F1 | Thời gian (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_scaled` *(không giảm chiều)* | — | — | 2,316 | — | `[điền]` | `[điền]` | `[điền]` | `[điền]` |
| `ig_1500_only` *(chỉ IG)* | 1500 | — | 1,500 | — | `[điền]` | `[điền]` | `[điền]` | `[điền]` |
| `pca_95_only` *(chỉ PCA)* | — | 0.95 | `[điền]` | ~95.0% | `[điền]` | `[điền]` | `[điền]` | `[điền]` |
| `ig_1500_pca_95` | 1500 | 0.95 | `[điền]` | ~95.0% | `[điền]` | `[điền]` | `[điền]` | `[điền]` |
| `ig_1200_pca_95` | 1200 | 0.95 | `[điền]` | ~95.0% | `[điền]` | `[điền]` | `[điền]` | `[điền]` |
| `ig_1200_pca_90` | 1200 | 0.90 | `[điền]` | ~90.0% | `[điền]` | `[điền]` | `[điền]` | `[điền]` |
| `ig_1000_pca_256` | 1000 | 256 | 256 | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` |

### Bảng 5.2. Kết quả Giai đoạn 2 — Top 5 cấu hình Random Forest tốt nhất (Stratified 5-Fold CV)

| Hạng | `n_estimators` | `max_depth` | `max_features` | `min_samples_split` | `min_samples_leaf` | `class_weight` | CV Top-1 (mean ± std) | CV Top-3 (mean ± std) | CV Macro F1 (mean ± std) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` |
| 2 | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` |
| 3 | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` |
| 4 | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` |
| 5 | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` | `[điền]` |

### Bảng 5.3. Tổng kết cấu hình tối ưu đã lưu vào `models/`

- **Số chiều đặc trưng:** `2,316` → `IG([điền])` → `PCA([điền])` (bảo toàn `[điền]%` phương sai).
- **Siêu tham số Random Forest tối ưu:** `[điền từ rf_train_summary.json]`.
- **Điểm Stratified 5-Fold CV tốt nhất:** Top-1 = `[điền]`, Top-3 = `[điền]`, Macro F1 = `[điền]`.
- **Artifact đã xuất:** `models/scaler.joblib`, `models/selector_pca.joblib`, `models/rf_model.joblib`.
