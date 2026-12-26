# Phần Báo Cáo: Kiến trúc Hệ thống Suy luận (Inference), Hiệu chuẩn Xác suất Random Forest & Hướng dẫn Sử dụng Giao diện Web

**Đề tài:** *Xây dựng hệ thống nhận diện giống loài chim bằng kỹ thuật phân lớp dựa trên thuật toán Random Forest*  
*(Phụ trách: Huy — Thành viên 5 | Đồ án môn Khai phá Dữ liệu | Mã nguồn liên quan: `src/predict.py`, `models/calibration.json`, `tests/test_pipeline.py`, `app/`, `requirements.txt`, `.gitignore`)*

---

## 1. Mục tiêu và vai trò trong quy trình Khai phá Dữ liệu (CRISP-DM)

Trong quy trình Khai phá Dữ liệu chuẩn (**CRISP-DM**: *Hiểu bài toán → Hiểu dữ liệu → Chuẩn bị dữ liệu → Mô hình hóa → Đánh giá → Triển khai*), giai đoạn cuối cùng — **Triển khai (Deployment)** — chuyển hóa toàn bộ kết quả tiền xử lý ảnh, trích xuất đặc trưng, chọn lọc đặc trưng và phân lớp **Random Forest** thành một hệ thống suy luận trực quan, nhất quán và có thể kiểm chứng trực tiếp.

Phần công việc của Thành viên 5 giải quyết 4 mục tiêu kỹ thuật cốt lõi:
1. **Đóng gói luồng suy luận đầu-cuối (`src/predict.py`) không sai lệch huấn luyện–triển khai (*Zero Train–Serve Skew*):** Tái sử dụng trực tiếp pipeline tiền xử lý (`src/preprocessing.py`) và trích xuất đặc trưng 2,316 chiều HSV + HOG + LBP (`src/features.py`) của Huân cùng bộ biến đổi và mô hình Random Forest của Sáng (`src/feature_selection.py`, `models/*.joblib`).
2. **Hiệu chuẩn xác suất hậu nghiệm cho Random Forest 200 lớp (*OOB Temperature Scaling*):** Xử lý hiện tượng xác suất bỏ phiếu mềm thô của Random Forest bị dàn mỏng khi phân lớp trên số lớp lớn (200 loài), bảo toàn 100% thứ hạng dự đoán của mô hình và tuyệt đối không rò rỉ dữ liệu từ tập Test.
3. **Xây dựng ứng dụng Web Streamlit đa trang chuẩn tiếng Việt (`app/`):** Thanh điều hướng tiếng Việt có dấu đầy đủ, khung cắt vùng chim (ROI) tương tác 3 chế độ, hiển thị minh bạch song song **Xác suất hiệu chuẩn**, **Tỷ lệ phiếu bầu thô 500 cây RF** và **Tỷ trọng Top-3**, tra cứu đặc điểm loài từ `bird_info.csv` và trang phân tích mô hình 5 tab.
4. **Đảm bảo chất lượng & tính tái lập:** Bộ kiểm thử tự động theo phương pháp TDD (`tests/test_pipeline.py`), khóa đồng bộ phụ thuộc trong `requirements.txt` (`scikit-learn==1.10.0` khớp phiên bản tạo `rf_model.joblib`) và chuẩn hóa `.gitignore`.

---

## 2. Kiến trúc tổng thể hệ thống Demo

### 2.1. Sơ đồ kiến trúc 3 tầng và luồng dữ liệu

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                     TẦNG GIAO DIỆN WEB STREAMLIT (app/)                      │
│  • app/app.py                       : Trang Tổng quan đề tài & điều hướng    │
│  • app/pages/1_Nhan_dien_anh.py     : Nhận diện loài chim (ROI + Top-3)      │
│  • app/pages/2_Phan_tich_mo_hinh.py : Phân tích mô hình, EDA, Hiệu chuẩn     │
│  • app/components/image_cropper.py  : Khung cắt vùng chim (ROI) 3 chế độ     │
│  • app/components/charts.py         : Biểu đồ Plotly (Top-3, Reliability...) │
│  • app/components/loader.py         : Sidebar có dấu, CSS, Cache mô hình     │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    │ Gọi API BirdPredictor.predict()
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                   TẦNG LUỒNG SUY LUẬN (src/predict.py)                       │
│  Bước 1: coerce_image_to_bgr() — Chuẩn hóa mọi đầu vào (path/bytes/PIL/RGBA/ │
│          Grayscale) về mảng BGR uint8 3 kênh                                 │
│  Bước 2: clamp_bbox() + preprocess_image() (src/preprocessing.py)            │
│          ROI → nới 10% → GrabCut 3 vòng (fallback an toàn) → Blur 3×3        │
│          → CLAHE (Lab/L) → Resize giữ tỷ lệ & đệm 0 về (128×128×3) + Mask    │
│  Bước 3: extract_features() (src/features.py)                                │
│          HSV (512) + HOG (1,764) + LBP (40) = vector float32 (2,316 chiều)   │
│  Bước 4: transform_features() (src/feature_selection.py)                     │
│          StandardScaler (2,316) → SelectKBest Information Gain (1,100 chiều) │
│  Bước 5: rf_model.predict_proba() → OOB Temperature Scaling (T = 0.4515)     │
│          → Top-3 loài + xác suất hiệu chuẩn + phiếu RF thô + bird_info.csv   │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    │ Nạp 1 lần vào RAM (@st.cache_resource)
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                    TẦNG ARTIFACT & DỮ LIỆU (models/, data/, reports/)        │
│  • models/scaler.joblib          (StandardScaler, 2,316 chiều)               │
│  • models/selector_pca.joblib    (SelectKBest IG k=1,100, đủ 2,316 điểm)     │
│  • models/rf_model.joblib        (RandomForestClassifier 500 cây, 200 lớp)   │
│  • models/calibration.json       (Tham số hiệu chuẩn OOB T = 0.451549)       │
│  • models/label_map.json         (Ánh xạ class_id 0..199 -> tên loài)        │
│  • models/rf_train_summary.json & rf_cv_results.csv (Nhật ký 5-Fold CV)      │
│  • models/model_metrics.json     (Đối chứng DT/k-NN/Ablation — tự động nạp)  │
│  • data/metadata/bird_info.csv & splits.csv | reports/figures/ & tables/     │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 2.2. Hiệu chuẩn xác suất hậu nghiệm cho Random Forest 200 lớp (*OOB Temperature Scaling*)

**Vấn đề thực tế phát hiện khi kiểm thử:**
Khi dùng `RandomForestClassifier` (500 cây, `min_samples_split = 5`) phân lớp trên **200 loài chim**, trung bình mỗi ảnh có tới **153.7 / 200 loài** nhận được phiếu bầu mềm dương (`> 0`). Điều này đẩy xác suất bỏ phiếu mềm thô của ngay cả những ca dự đoán **đúng** bị dàn mỏng về mức rất nhỏ (*under-confident*, hiện tượng kinh điển của Random Forest theo Niculescu-Mizil & Caruana, 2005):
- Trên 2,358 ảnh Test, trung vị xác suất thô của các ca đoán **đúng Top-1** chỉ là **7.98%** (trung bình **6.60%** trên toàn tập Test, trong khi độ chính xác Top-1 thực tế là **27.40%** — chênh lệch hiệu chuẩn `ECE = 20.80%`).
- Ví dụ thực tế: ở khoảng phiếu bầu thô `6% – 8%` (gấp `12× – 16×` mức đoán ngẫu nhiên `0.50%`), độ chính xác thực tế của mô hình đã đạt **29.6% Top-1** và **53.1% Top-3**.

**Giải pháp chuẩn Khai phá Dữ liệu (giữ nguyên 100% mô hình Random Forest của Sáng):**
- Áp dụng **Temperature Scaling** với duy nhất 1 tham số dương $T > 0$ biến đổi trực tiếp phân bố xác suất bỏ phiếu mềm $p_c$ của 500 cây Random Forest:
  $$\hat{p}_c^{(T)} = \frac{p_c^{1/T}}{\sum_{j:\, p_j > 0} p_j^{1/T}} \quad (\text{với } p_c > 0), \qquad \hat{p}_c^{(T)} = 0 \quad (\text{với } p_c = 0)$$
- Phép biến đổi này là **đơn điệu nghiêm ngặt**, do đó **bảo toàn tuyệt đối 100% nhãn dự đoán Top-1 và thứ hạng Top-3** của `models/rf_model.joblib`, không thay đổi một cây quyết định nào.
- **Nguyên tắc chống rò rỉ dữ liệu:** Tham số $T$ được ước lượng **duy nhất trên 9,429 mẫu tập Train** bằng xác suất **Out-Of-Bag (OOB)** của chính 500 cây trong `rf_model.joblib` (`bootstrap=True`), tối thiểu hóa hàm **Multi-class Brier Score** (một *strictly proper scoring rule* bị chặn, không bị phân kỳ khi xác suất OOB có nhiều lớp 0 phiếu). Kết quả tối ưu lưu tại `models/calibration.json` với **$T = 0.451549$**.

**Kết quả kiểm chứng hiệu chuẩn thực đo:**

| Tập đánh giá | Chỉ số | Phiếu bầu thô RF ($T = 1.0$) | Sau hiệu chuẩn OOB ($T = 0.4515$) | Cải thiện |
| :--- | :--- | :---: | :---: | :---: |
| **Train OOB** *(9,429 ảnh — dùng để fit $T$)* | Sai số hiệu chuẩn **ECE** ↓ | 16.65% | **3.10%** | Giảm **5.4×** |
| **Train OOB** | Multi-class Brier Score ↓ | 0.9358 | **0.8782** | Giảm 0.0576 |
| **Test độc lập** *(2,358 ảnh — không rò rỉ)* | Sai số hiệu chuẩn **ECE** ↓ | 20.80% | **3.67%** | Giảm **5.7×** |
| **Test độc lập** | Multi-class Brier Score ↓ | 0.9334 | **0.8571** | Giảm 0.0763 |
| **Test độc lập** | Xác suất Top-1 trung bình *(so với Acc 27.40%)* | 6.60% | **24.26%** | Sát độ chính xác thật |

### 2.3. Các quyết định kỹ thuật trọng yếu khác

1. **Giữ nguyên ảnh gốc khi cắt ROI để đồng bộ GrabCut:** Thành phần `app/components/image_cropper.py` lấy tọa độ `bbox = (x, y, w, h)` theo hệ quy chiếu ảnh gốc, cho phép `src/preprocessing.py` tự nới biên `10%` để GrabCut học mẫu nền y hệt quá trình huấn luyện trên CUB-200-2011.
2. **Cache tài nguyên dùng chung (`@st.cache_resource`):** `models/rf_model.joblib` (~353 MB) được nạp duy nhất 1 lần vào RAM qua `app/components/loader.py::get_predictor()`.
3. **Giao diện chuẩn tiếng Việt có dấu & không cắt chữ:** Tắt thanh điều hướng tự sinh theo tên file (`showSidebarNavigation = false`) để loại bỏ nhãn không dấu (`app`, `Nhan dien anh`, `Phan tich mo hinh`), thay bằng Sidebar tiếng Việt có dấu đầy đủ (`Tổng quan đề tài`, `Nhận diện loài chim`, `Phân tích mô hình & EDA`), dùng font **Be Vietnam Pro** và lưới thẻ thông số tự co giãn (`render_stat_grid`) không bao giờ cắt chữ.
4. **Tích hợp mềm với phần đối chứng (`model_metrics.json` & `reports/`):** Trang Phân tích mô hình tự động đọc `models/model_metrics.json`, `reports/figures/*.png` và `reports/tables/*.csv`, đồng thời hiển thị đầy đủ EDA, 5-Fold CV, Feature Importance, Reliability Diagram và phân tích lỗi trên tập Test.

---

## 3. Kiểm thử tự động đầu-cuối (`tests/test_pipeline.py`)

Bộ kiểm thử `tests/test_pipeline.py` được xây dựng theo quy trình **TDD (Red → Green)** với **11 kịch bản** kiểm chứng:
1. Chuẩn hóa & kẹp biên `bbox`, tách chuỗi thuộc tính `top_attributes_scores`.
2. Pipeline đầu-cuối trên nhiều định dạng ảnh (`JPEG`, ảnh xám 1 kênh `bytes`, `PNG RGBA` 4 kênh `BytesIO`, `PIL.Image`, có `bbox` chạy GrabCut và `bbox=None` fallback toàn khung) và tính tái lập tuyệt đối (`atol=1e-7`).
3. Xử lý ngoại lệ với ảnh rỗng, ảnh hỏng, `top_k < 1`.
4. Kiểm chứng trên **mô hình thật 200 lớp** (`models/rf_model.joblib`) với ảnh bất kỳ và đối chiếu chính xác (`atol=1e-6`) giữa `predict_from_preprocessed()` trên `data/processed/test/` với `data/features/X_test.npy`.
5. Kiểm thử toán học **Temperature Scaling & ECE**: xử lý an toàn phần tử `0.0`, bảo toàn 100% thứ hạng Top-K, fallback an toàn `T = 1.0` khi thiếu `calibration.json`, xác minh Multi-class Brier Score xử lý tốt ma trận OOB thưa, và kiểm thử biểu đồ Top-K (2 chế độ) cùng Reliability Diagram.

---

## 4. Hướng dẫn cài đặt và sử dụng giao diện Web Streamlit

### 4.1. Cài đặt môi trường & chạy kiểm thử

```powershell
# Bước 1: Chuyển vào thư mục dự án
cd D:\bird_rf_classifier

# Bước 2: Cài đặt thư viện (khóa scikit-learn==1.10.0 khớp rf_model.joblib)
python -m pip install -r requirements.txt

# Bước 3: (Tùy chọn) Tái tạo tệp hiệu chuẩn OOB trên tập Train
python -m src.predict --fit-calibration

# Bước 4: Chạy toàn bộ kiểm thử tự động của dự án
pytest -q
```

### 4.2. Khởi chạy Web Streamlit và dòng lệnh (CLI)

- **Khởi chạy ứng dụng Web (hoặc nhấn `Ctrl + Shift + B` / `F5` trong VS Code):**
  ```powershell
  python -m streamlit run app/app.py
  ```
  Trình duyệt mở tại `http://localhost:8501`.
- **Chạy suy luận nhanh qua CLI:**
  ```powershell
  python -m src.predict --image "đường\dẫn\ảnh_chim.jpg" --top-k 3
  python -m src.predict --image "đường\dẫn\ảnh_chim.jpg" --bbox 60 30 220 190 --top-k 3 --json
  ```

### 4.3. Hướng dẫn sử dụng 3 màn hình giao diện Web

1. **Tổng quan đề tài (`app.py`):** Xem nhanh 4 KPI chính, quy trình 5 bước của nhóm, bảng thông số Random Forest (kèm hệ số hiệu chuẩn OOB), trạng thái các tệp artifact và nút chuyển nhanh sang 2 trang chức năng.
2. **Nhận diện loài chim (`1_Nhan_dien_anh.py`):**
   - Chọn **Tải ảnh từ máy tính** (hỗ trợ kéo khung trực tiếp trên ảnh, chỉnh thanh trượt tọa độ kèm khung nới 10% cho GrabCut, hoặc dùng toàn ảnh) **hoặc** chọn **Thử nhanh ảnh mẫu từ tập Test** (2,358 ảnh CUB-200 có sẵn nhãn thật để đối chiếu khi bảo vệ đồ án).
   - Nhấn **Nhận diện loài chim** để xem thẻ kết quả Hạng #1 (hiển thị **Xác suất hiệu chuẩn**, mức độ tin cậy, **Phiếu bầu thô 500 cây RF**, hệ số vượt nền ngẫu nhiên `×` và **Tỷ trọng trong Top-3**).
   - Chuyển đổi qua lại giữa **Xác suất đã hiệu chuẩn** và **Phiếu bầu thô 500 cây RF** ngay trên biểu đồ, mở hộp đối chiếu 3 bước tiền xử lý ảnh, xem đặc điểm loài đọc từ `bird_info.csv` và tải xuống kết quả `.json`.
3. **Phân tích mô hình & EDA (`2_Phan_tich_mo_hinh.py`):**
   - **Tab 1:** EDA bộ dữ liệu sạch 11,787 ảnh / 200 loài & bảng tra cứu nhanh `bird_info.csv`.
   - **Tab 2:** Phân tích GrabCut & phân bố Information Gain theo 3 khối `HSV / HOG / LBP`.
   - **Tab 3:** Biểu đồ Stratified 5-Fold CV (Giai đoạn 1 & 2) và Gini Feature Importance từ `rf_model.joblib`.
   - **Tab 4:** Tự động nạp đối chứng mô hình & Ablation Study từ `models/model_metrics.json` cùng thư viện `reports/figures/` và `reports/tables/`.
   - **Tab 5:** Đánh giá tập Test, **Biểu đồ kiểm chứng hiệu chuẩn (Reliability Diagram & ECE)**, Top loài dự đoán tốt nhất / khó nhất, Top cặp loài dễ nhầm và Ma trận nhầm lẫn tương tác theo họ chim.
