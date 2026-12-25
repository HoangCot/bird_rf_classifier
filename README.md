# Bird RF Classifier — Nhận diện 200 loài chim bằng Random Forest

- **Nguồn dataset**: [CUB-200-2011 (Kaggle)](https://www.kaggle.com/datasets/wenewone/cub2002011) — **200 loài chim**, **11,788 ảnh chuẩn** (41–60 ảnh/loài; 14 loài dưới 55 ảnh, thấp nhất là `006.Least_Auklet` với 41 ảnh).

## Dữ liệu sử dụng từ `dataset/`
Chỉ đọc trực tiếp từ `dataset/CUB_200_2011/` (không nhân bản sang `data/raw/` và không xóa/sửa file gốc):
- `images/` + `images.txt`: giữ đúng **11,788 bản ghi chuẩn** theo `images.txt` (không dùng `os.walk`/`glob` để tránh nạp trùng). Trong 11,796 file trên đĩa có 8 file `*_rgb.jpg` ngoài `images.txt`, tương ứng 1-1 với 8 ảnh gốc xám 1 kênh (`L`). Tại bước làm sạch, **8 bản ghi `image_id` đó đã được trỏ `rel_path` sang đúng bản `*_rgb.jpg` tương ứng** và chỉ giữ duy nhất 1 bản cho mỗi `image_id` (đảm bảo 11,788 ảnh đang hoạt động đều là `RGB` 3 kênh).
- `classes.txt` + `image_class_labels.txt`: nhãn 200 loài (`1..200` ánh xạ về `0..199`).
- `bounding_boxes.txt`: tọa độ khung chứa chim `(x, y, w, h)` để cắt ROI và khởi tạo GrabCut. Đã kẹp biên 30 bbox vượt kích thước ảnh về `[0, W]` × `[0, H]` và xác nhận `0` bbox nhỏ hơn `32×32` (lưu tọa độ sạch vào metadata thay vì ghi đè ảnh gốc).
- `attributes/attributes.txt` + `attributes/class_attribute_labels_continuous.txt`: sinh mô tả đặc điểm nhận dạng cho `bird_info.csv`.
- *Không sử dụng*: `dataset/cvpr2016_cub/` (~5.87 GB dữ liệu text/Zero-Shot), `parts/`, `image_attribute_labels*.txt`, `segmentations/`, `train_test_split.txt` (tự chia Stratified 80/20).

## Quy ước xử lý 8 ảnh xám → `*_rgb.jpg`
- Cả 8 ảnh gốc mode `L` khớp đúng kích thước `(W, H)` với 8 bản `*_rgb.jpg` mode `RGB` (thuộc 7 loài; riêng `063.Ivory_Gull` có 2 ảnh).
- Metadata lưu vết đầy đủ gồm `rel_path` (đang trỏ tới `*_rgb.jpg`), `orig_rel_path` (đường dẫn gốc trong `images.txt`), `is_grayscale = True`, `used_rgb_twin = True`, `rgb_status = redirected`; các cột `file_name`, `file_size`, `md5` cũng đã cập nhật theo file `*_rgb.jpg`.
- Cả 8 bản `*_rgb.jpg` là bản nhân bản 3 kênh từ ảnh xám (`max|R-G| = max|R-B| = 0`, sai số nén lại JPEG `MAE = 0.63 – 3.38`).
- Trong `src/preprocessing.py` vẫn giữ bước ép ảnh về 3 kênh BGR (`load_image_bgr()`) để đảm bảo an toàn khi người dùng tải ảnh xám hoặc PNG `RGBA` lên Web demo.
- **Lưu ý khi code**: luôn đọc đường dẫn ảnh từ cột `rel_path` trong `data/metadata/splits.csv` (hoặc `step3_clean.csv`), không đọc trực tiếp `images.txt` nữa để không bị nạp lại 8 ảnh xám cũ.

## Cấu trúc code
```text
bird-rf-classifier/
├── app/
│   ├── app.py                      # Trang tổng quan & điều hướng
│   ├── components/
│   │   ├── charts.py               # Biểu đồ Top-3, EDA, phân bố
│   │   └── image_cropper.py        # Khung cắt ROI ảnh tải lên
│   └── pages/
│       ├── 1_Nhan_dien_anh.py      # Tải ảnh, cắt ROI, dự đoán
│       └── 2_Phan_tich_mo_hinh.py  # EDA, đối chứng, ma trận nhầm lẫn
├── dataset/
│   └── CUB_200_2011/               # Dữ liệu gốc (giữ nguyên)
├── data/
│   ├── processed/                  # Ảnh ROI, Blur, CLAHE, 128x128
│   ├── features/                   # Cache X/y train/test (2316 chiều)
│   └── metadata/
│       ├── cub_merged.csv          # Bảng ghép 4 file txt gốc
│       ├── step1-3_*.csv           # Kết quả & log làm sạch B1–B3
│       ├── bird_info.csv           # Thông tin 200 loài (0..199)
│       ├── dataset_stats.csv       # Thống kê số ảnh, ảnh xám/RGB
│       └── splits.csv              # Chia 80/20, bbox & path RGB
├── models/
│   ├── rf_model.joblib             # Mô hình Random Forest tốt nhất
│   ├── scaler.joblib               # StandardScaler (fit Train)
│   ├── selector_pca.joblib         # Chọn IG / PCA (fit Train)
│   ├── label_map.json              # Ánh xạ 0..199 -> tên loài
│   └── model_metrics.json          # Top-1/3, Macro F1 cho Web
├── reports/
│   ├── figures/                    # Biểu đồ EDA, CM, Ablation
│   └── tables/                     # Bảng CSV đối chứng mô hình
├── scripts/
│   ├── audit_dataset.py            # Khảo sát CUB-200-2011
│   ├── step1_dedup.py              # B1: khóa images.txt, check MD5
│   ├── clean_step2.py              # B2: check pixel, trỏ *_rgb.jpg
│   ├── clean_step3.py              # B3: kẹp biên 30 bbox (>=32px)
│   ├── prepare_data.py             # Tạo metadata & splits 80/20
│   ├── build_features.py           # Tiền xử lý & xuất cache .npy
│   └── run_experiments.py          # Chạy train, đối chứng, báo cáo
├── src/
│   ├── __init__.py
│   ├── config.py                   # Đường dẫn & hằng số chung
│   ├── data_prep.py                # Đọc step3, chia Stratified 80/20
│   ├── preprocessing.py            # BGR 3 kênh, ROI, GrabCut, CLAHE
│   ├── features.py                 # HSV 512 + HOG 1764 + LBP 40
│   ├── feature_selection.py        # Scaler, IG & PCA (fit Train)
│   ├── train.py                    # Train RF + Stratified 5-Fold
│   ├── compare_models.py           # Đối chứng DT, k-NN, Ablation
│   ├── evaluate.py                 # Top-1/3, F1, CM, phân tích lỗi
│   └── predict.py                  # Tải artifact, dự đoán Top-3
├── tests/
│   ├── test_features.py            # Kiểm tra vector 2316, float32
│   └── test_pipeline.py            # Kiểm tra luồng ảnh -> Top-3
├── .gitignore
├── README.md
└── requirements.txt
```


## Lý do chọn tỷ lệ chia Stratified Train/Test 80/20

Trên **11,787 ảnh sạch** (200 loài, `41–60` ảnh/loài), nhóm tự chia **Stratified 80/20** (`random_state=42`) thay cho `train_test_split.txt` gốc:

| Tỷ lệ | Tổng Train / Test | Ảnh/loài (Train / Test) | Train con mỗi vòng 5-Fold | Đánh giá |
| :--- | :---: | :---: | :---: | :--- |
| **50/50** *(file gốc)* | 5,994 / 5,794 *(11,788 ảnh)* | ~20–30 / ~20–29 | ~16–24 | Thiếu mẫu Train cho RF học 2,316 chiều |
| **70/30** | ~8,251 / ~3,536 | ~29–42 / ~12–18 | ~23–34 | Loài ít ảnh (41–50) còn mỏng khi chạy 5-Fold |
| **80/20** *(Đã chọn)* | **9,429 / 2,358** | **~33–48 / ~8–12** | **~26–38** | **Cân bằng tốt nhất cho Train, CV và Test** |
| **90/10** | ~10,608 / ~1,179 | ~37–54 / ~4–6 | ~30–43 | Test quá mỏng; sai 1 ảnh lệch 16.7%–25%/loài |

**4 lý do cốt lõi:**
- **Ưu tiên dữ liệu học cho Random Forest:** Huấn luyện từ đầu trên vector thủ công **2,316 chiều** (không *pre-trained*), mức 80/20 tăng thêm **~57%** mẫu Train so với bản gốc (`9,429` vs `5,994`), giúp cây quyết định tách nhánh ổn định hơn.
- **Đủ mẫu cho `Stratified 5-Fold CV`:** Mỗi vòng lặp chỉ dùng 4/5 tập Train (`64%` tổng dữ liệu ≈ `26–38` ảnh/loài) để huấn luyện và 1/5 (`~6–10` ảnh/loài) để kiểm định, tránh dao động điểm CV ở các loài ít ảnh.
- **Tập Test đủ tin cậy và gọn nhẹ:** `2,358` ảnh Test (`8–12` ảnh/loài) đảm bảo ổn định khi tính `Top-1`, `Top-3`, `Macro F1` và chạy đối chứng nhanh.
- **Bắt buộc dùng `Stratified`:** Giữ nguyên tỷ lệ 80/20 đồng đều trên cả 200 loài, tránh dồn lệch các loài ít ảnh (như `006.Least_Auklet`, 41 ảnh).

> **Lưu ý đối chứng:** Do sử dụng chia 80/20 và đã loại 1 ảnh trùng MD5, kết quả thực nghiệm chỉ so sánh nội bộ giữa các mô hình (`RF`, `DT`, `k-NN`, trước/sau `IG-PCA`, `Ablation Study`) trên cùng `data/metadata/splits.csv`, không so trực tiếp với các bài báo dùng bản gốc `5,994 / 5,794`.

## Báo cáo tiền xử lý và trích xuất đặc trưng

- Báo cáo Mốc 3–4: [docs/bao-cao-tien-xu-ly-va-trich-xuat-dac-trung.md](docs/bao-cao-tien-xu-ly-va-trich-xuat-dac-trung.md)
- Hình minh họa: `reports/figures/pipeline_steps_id1564.png`, `reports/figures/grabcut_fallback_id179.png`
- Bảng thống kê: `reports/tables/`
- Kiểm tra lại đầu ra đầy đủ 11.787 ảnh:
  ```powershell
  python scripts/verify_features.py --recheck all --report reports/tables/verification_summary.json
  ```
