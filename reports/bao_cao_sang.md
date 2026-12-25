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

## 5. Kết quả thực nghiệm trên bộ dữ liệu CUB-200-2011 thật

Toàn bộ thực nghiệm được thực hiện trên tập huấn luyện gồm **9,429 ảnh** (200 loài chim, vector đặc trưng `2,316` chiều `float32` gồm `HSV 512 + HOG 1,764 + LBP 40`), sử dụng `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` với cơ chế fit độc lập `StandardScaler`, `Information Gain` và `PCA` bên trong từng fold. Quá trình đánh giá gồm 2 đợt có kiểm soát:
- **Đợt 1 (đối chứng toàn diện IG vs PCA vs IG+PCA):** `python -u -m src.train --search-mode randomized --n-iter 20 --scoring macro_f1`.
- **Đợt 2 (tinh chỉnh chuyên sâu nhánh IG-only sau khi phát hiện PCA làm suy giảm mạnh hiệu năng Random Forest):** `python -u -m src.train --feature-mode ig_only --allow-no-reduction --search-mode randomized --n-iter 10 --scoring macro_f1`.

### Bảng 5.1. Kết quả Giai đoạn 1 — So sánh toàn diện các phương án chọn lọc / giảm chiều (Stratified 5-Fold CV, RF cơ sở 200 cây)

| Cấu hình | `ig_k` | `pca_n_components` | Số chiều sau biến đổi | Phương sai PCA (%) | CV Top-1 Acc | CV Top-3 Acc | CV Macro F1 | Thời gian (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_scaled` *(không giảm chiều)* | — | — | 2,316 | — | 22.62% ± 0.41% | 37.93% ± 0.87% | 20.66% ± 0.33% | 313.45 |
| `ig_500_only` *(chỉ IG)* | 500 | — | 500 | — | 21.65% ± 1.06% | 37.53% ± 1.47% | 19.69% ± 1.05% | **105.89** |
| `ig_800_only` *(chỉ IG)* | 800 | — | 800 | — | 22.61% ± 0.88% | 37.31% ± 1.14% | 20.75% ± 0.79% | 139.43 |
| **`ig_1100_only`** *(chỉ IG — **Tối ưu**)* | **1,100** | **—** | **1,100** | **—** | **23.13% ± 0.92%** | **38.37% ± 1.04%** | **21.15% ± 0.74%** | **168.90** |
| `ig_1500_only` *(chỉ IG)* | 1,500 | — | 1,500 | — | 22.84% ± 0.80% | 37.66% ± 0.82% | 20.80% ± 0.68% | 192.71 |
| `pca_95_only` *(chỉ PCA)* | — | 0.95 | 802 | 95.01% | 8.47% ± 0.76% | 16.05% ± 0.75% | 7.02% ± 0.64% | 626.40 |
| `ig_1500_pca_95` | 1,500 | 0.95 | 567 | 95.01% | 10.01% ± 0.63% | 19.06% ± 0.92% | 8.41% ± 0.53% | 453.88 |
| `ig_1200_pca_95` | 1,200 | 0.95 | 481 | 95.01% | 10.39% ± 0.63% | 19.77% ± 0.94% | 8.91% ± 0.52% | 365.04 |
| `ig_1200_pca_90` | 1,200 | 0.90 | 335 | 90.03% | 11.56% ± 0.79% | 21.04% ± 1.29% | 9.94% ± 0.79% | 292.92 |
| `ig_1000_pca_256` *(tốt nhất nhóm IG+PCA)* | 1,000 | 256 | 256 | 87.48% | 12.26% ± 0.99% | 22.23% ± 1.20% | 10.56% ± 1.00% | 225.56 |

#### Phân bố điểm Information Gain theo 3 nhóm đặc trưng (khi giữ Top `1,100 / 2,316` chiều trên toàn tập Train)

| Nhóm đặc trưng | Số chiều gốc | Số chiều được giữ (`ig_k = 1,100`) | Tỷ lệ giữ lại | IG trung bình | IG cực đại |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LBP** *(kết cấu bộ lông)* | 40 | **40** | **100.0%** | **0.1041** | 0.1686 |
| **HSV** *(màu sắc lông/mỏ/cánh)* | 512 | **294** | **57.4%** | 0.0892 | **0.3225** |
| **HOG** *(hình dạng, biên cạnh)* | 1,764 | **766** | 43.4% | 0.0556 | 0.1638 |
| **Tổng cộng** | **2,316** | **1,100** | **47.5%** | — | — |

**Phân tích khoa học từ Giai đoạn 1:**
1. **Information Gain tạo đường cong tối ưu rõ nét tại `ig_k = 1,100`:** Cắt giảm tới **52.5% số chiều** (`2,316 → 1,100`) giúp loại bỏ 998 chiều HOG nhiễu/dư thừa trong khi bảo toàn **100% khối LBP** và **57.4% khối màu HSV giàu thông tin nhất** (`max IG = 0.3225`). Nhờ đó, `ig_1100_only` vượt `raw_scaled` trên **cả 3 chỉ số** (Top-1: `22.62% → 23.13%`, Top-3: `37.93% → 38.37%`, Macro F1: `20.66% → 21.15%`) và giảm gần một nửa thời gian huấn luyện (`313.45s → 168.90s`). Khi cắt quá mạnh xuống `500` chiều, việc mất quá nhiều thông tin hình dáng HOG làm Top-1 tụt về `21.65%`.
2. **Vì sao PCA làm giảm một nửa độ chính xác của Random Forest?** Toàn bộ cấu hình có PCA chỉ đạt `8.47% – 12.26%` CV Top-1:
   - Cây quyết định trong Random Forest phân nhánh **song song trục tọa độ** ($x_j \le \theta$), phát huy tối đa hiệu quả khi từng chiều đơn lẻ mang ngữ nghĩa phân tách sắc nét (ví dụ một bin màu HSV đỏ/vàng rực hoặc một vùng kết cấu LBP đặc trưng).
   - PCA xoay trực giao toàn bộ không gian thành tổ hợp tuyến tính dày đặc trộn lẫn cả 3 khối HSV + HOG + LBP (vốn có 76% số chiều là HOG), làm nhòe ranh giới phân tách đơn trục của các bin màu HSV thưa.
   - Do đó, nhóm quyết định chọn nhánh **`IG(1,100)` (`pca="passthrough"`)** lưu trong `models/selector_pca.joblib` cho mô hình chính thức — vừa đảm bảo giữ nguyên chuẩn `Pipeline` cho Web demo và đối chứng, vừa nâng độ chính xác gấp gần 2 lần.

### Bảng 5.2. Kết quả Giai đoạn 2 — Top 5 cấu hình Random Forest tốt nhất trên `ig_1100_only` (Stratified 5-Fold CV)

| Hạng | `n_estimators` | `max_depth` | `max_features` | `min_samples_split` | `min_samples_leaf` | `class_weight` | CV Top-1 (mean ± std) | CV Top-3 (mean ± std) | CV Macro F1 (mean ± std) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **500** | **`None`** | **`sqrt`** | **5** | **1** | **`balanced_subsample`** | **25.43% ± 0.57%** | **41.98% ± 0.94%** | **23.25% ± 0.23%** |
| 2 | 500 | `None` | `sqrt` | 5 | 2 | `None` | 25.25% ± 1.15% | 41.78% ± 1.31% | 23.05% ± 1.18% |
| 3 | 500 | `None` | `0.05` | 10 | 1 | `balanced` | 25.19% ± 0.86% | **42.39% ± 0.60%** | 22.97% ± 0.63% |
| 4 | 300 | 40 | `sqrt` | 2 | 1 | `balanced` | 24.42% ± 1.03% | 39.68% ± 1.50% | 22.38% ± 0.83% |
| 5 | 300 | `None` | `sqrt` | 2 | 1 | `balanced` | 24.24% ± 1.20% | 40.11% ± 1.23% | 22.16% ± 0.86% |

**Nhận xét xu hướng tối ưu siêu tham số Random Forest:**
- **`n_estimators = 500` và `max_depth = None`:** Trên bài toán phân lớp tinh 200 loài chim, tăng số cây từ `200 → 300 → 500` và cho phép cây phát triển đủ sâu (kiểm soát overfitting bằng `min_samples_split = 5`) giúp nâng CV Top-1 từ `23.13%` lên `25.43%` (+2.30%) và CV Top-3 từ `38.37%` lên `41.98%` (+3.61%).
- **`max_features = "sqrt"` vượt trội so với `"log2"` và nhanh hơn `0.05`:** Với 1,100 đặc trưng, `log2(1100) ≈ 10` quá ít đặc trưng xét mỗi nút chia khiến CV Top-1 giảm xuống chỉ còn `22.65% – 23.18%`; ngược lại `sqrt(1100) ≈ 33` đạt điểm cao nhất (`25.43%`) trong khi nhanh hơn `0.05` (`55` đặc trưng/nút: `432s` so với `698s`).
- **`class_weight = "balanced_subsample"` tăng mạnh độ ổn định:** Không chỉ đạt `Macro F1` cao nhất (`23.25%`) mà còn giảm độ lệch chuẩn giữa 5 fold xuống chỉ còn **`± 0.23%`** (ổn định gấp 5 lần so với `class_weight = None` có độ lệch `± 1.18%`).

### Bảng 5.3. Đối chiếu mô hình tốt nhất hai nhánh (IG+PCA vs IG-only) và tổng kết artifact chính thức

| Tiêu chí | Nhánh đối chứng `IG(1,000) + PCA(256)` *(Đợt 1)* | **Nhánh chính thức `IG(1,100)` *(Đợt 2 — Đã lưu)*** | Mức cải thiện |
| :--- | :---: | :---: | :---: |
| Số chiều đưa vào RF | 256 *(giữ 87.40% phương sai PCA)* | **1,100** *(294 HSV + 766 HOG + 40 LBP)* | — |
| Cấu hình RF tốt nhất | `500` cây, `depth=40`, `sqrt`, `split=2`, `leaf=2`, `balanced_subsample` | **`500` cây, `depth=None`, `sqrt`, `split=5`, `leaf=1`, `balanced_subsample`** | — |
| **Stratified 5-Fold CV Top-1** | 14.14% ± 1.07% | **25.43% ± 0.57%** | **+11.29%** |
| **Stratified 5-Fold CV Top-3** | 26.59% ± 1.73% | **41.98% ± 0.94%** | **+15.39%** |
| **Stratified 5-Fold CV Macro F1** | 11.93% ± 0.95% | **23.25% ± 0.23%** | **+11.32%** |
| **Test Top-1 Accuracy** *(2,358 ảnh)* | 16.07% | **27.40%** *(~54.8× đoán ngẫu nhiên 0.5%)* | **+11.33%** |
| **Test Top-3 Accuracy** *(2,358 ảnh)* | 28.03% | **43.94%** | **+15.91%** |
| **Test Macro F1-score** *(2,358 ảnh)* | 13.87% | **25.39%** | **+11.52%** |

**Các tệp bàn giao chính thức đã lưu và kiểm chứng nạp lại (`joblib.load` + suy luận Top-3):**
- `models/scaler.joblib` (`0.05 MB`) — `StandardScaler` fit duy nhất trên 9,429 mẫu Train.
- `models/selector_pca.joblib` (`0.02 MB`) — `Pipeline([("ig", SelectKBest(k=1100)), ("pca", "passthrough")])` giữ đủ `scores_` 2,316 chiều cho phân tích Feature Importance.
- `models/rf_model.joblib` (`353.13 MB`, nén `compress=3`) — mô hình `RandomForestClassifier` tốt nhất (500 cây, `balanced_subsample`).
- `models/rf_cv_results.csv` & `models/rf_train_summary.json` — bảng kết quả chi tiết 5-Fold CV và thông số tổng kết.
