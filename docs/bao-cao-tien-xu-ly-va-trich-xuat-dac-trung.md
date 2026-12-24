# Báo cáo tiền xử lý và trích xuất đặc trưng — Bird RF Classifier

Tài liệu bàn giao Mốc 3–4 cho phần **tiền xử lý ảnh và trích xuất đặc trưng**
theo [kế hoạch](ke-hoach-tien-xu-ly-va-trich-xuat-dac-trung.md).

## 1. Kết quả bàn giao

Toàn bộ **11.787 ảnh** trong `data/metadata/splits.csv` đã được tiền xử lý và
trích xuất thành công:

| Tập | Số ảnh | Số lớp | `X` | `y` |
| --- | ---: | ---: | --- | --- |
| Train | 9.429 | 200 (0..199) | `data/features/X_train.npy` — `(9429, 2316)`, `float32` | `data/features/y_train.npy` — `(9429,)`, `int64` |
| Test | 2.358 | 200 (0..199) | `data/features/X_test.npy` — `(2358, 2316)`, `float32` | `data/features/y_test.npy` — `(2358,)`, `int64` |
| **Tổng** | **11.787** | 200 | `X_train` 87,4 MB + `X_test` 21,8 MB | |

- Mọi giá trị trong `X` đều hữu hạn; nhãn `y` khớp `class_id` trong CSV.
- ID `3340` (ảnh trùng MD5 đã loại) không có trong dữ liệu; không dùng
  `image_id - 1` làm chỉ số hàng.
- 8 ảnh `used_rgb_twin` được đọc đúng bản `*_rgb.jpg` theo cột `rel_path`.
- Đã lưu **23.574 PNG**: 11.787 ảnh BGR `128×128×3` và 11.787 mask `128×128`
  (`255` = chim, `0` = nền/vùng đệm) tại `data/processed/<split>/`.
- `data/features/index.csv` giữ thứ tự hàng: toàn bộ `train` (ID tăng dần) rồi
  `test` (ID tăng dần), kèm `row_index` cục bộ của từng tập.
- `data/features/feature_spec.json` ghi tham số, thư viện, seed và quy ước cột;
  `timings.csv` ghi thời gian từng ảnh; `run_summary.json` tổng hợp trạng thái.

Kết quả kiểm tra đọc lại đầu ra:

- Chạy `python scripts/verify_features.py --recheck all --report reports/tables/verification_summary.json`
  (99,2 giây): **ĐẠT** (`"ok": true`).
- `index.csv` và `timings.csv` đủ 11.787 dòng, đúng thứ tự train rồi test,
  `image_id` tăng dần, khớp CSV; không có ID 3340; `y` khớp `class_id`.
- `X_train`/`X_test` đúng shape, `float32`, hữu hạn; mỗi tập đủ 200 lớp;
  `run_summary.json` và `feature_spec.json` khớp số liệu thực tế.
- Đúng 11.787 PNG ảnh + 11.787 PNG mask, không thiếu/thừa; mask chỉ chứa
  `0/255`; nền và vùng đệm bằng `0`. Tỷ lệ tiền cảnh nhỏ nhất `0,52%`,
  trung vị `26,50%`, trung bình `28,27%`, lớn nhất `100%`.
- Trích xuất lại `extract_features` từ **toàn bộ** 11.787 cặp PNG ảnh + mask:
  sai lệch tuyệt đối lớn nhất so với `X` đã lưu là `0.0` (ngưỡng `1e-6`).
- `pytest -q`: **57 passed** (54 test trước đó + 3 test cho `verify_features.py`).
- Báo cáo máy đọc: [verification_summary.json](../reports/tables/verification_summary.json).

## 2. Tiền xử lý từng bước

Cấu hình đã chốt trên train (giữ nguyên cho test và web):

| Tham số | Giá trị |
| --- | --- |
| Ảnh đầu vào | BGR `uint8` 3 kênh (ảnh xám/RGBA được đưa về BGR) |
| Ảnh đầu ra | BGR `uint8` `(128, 128, 3)` |
| Mask đầu ra | `uint8` `(128, 128)`, chỉ chứa `0` / `255` |
| Nới vùng làm việc | 10% mỗi phía, giới hạn trong ảnh |
| GrabCut | 3 vòng, seed `42`, khởi tạo bằng hình chữ nhật ROI |
| Ngưỡng mask rỗng | tỷ lệ tiền cảnh sau resize `< 0,005` → fallback |
| Làm mượt | Gaussian Blur `3×3`, `sigma = 0` |
| Tăng tương phản | CLAHE trên kênh `L` của Lab, `clipLimit = 2.0`, lưới `8×8` |
| Chuẩn hóa kích thước | giữ tỷ lệ, căn giữa, đệm `0` tới `128×128` |

Quy trình một ảnh:

1. `load_image_bgr()` đọc ảnh từ đường dẫn, bytes hoặc file tải lên; đưa ảnh
   xám/RGBA về BGR `uint8` 3 kênh.
2. Kiểm tra kích thước ảnh khớp `(width, height)` trong CSV; kiểm tra bbox
   `(x, y, w, h)` sau khi kẹp biên. Cạnh phải/dưới được phép chạm đúng biên ảnh.
3. Nếu bbox phủ toàn ảnh: bỏ qua GrabCut, giữ ROI gốc, đánh dấu `fallback_full_frame`.
4. Ngược lại, nới vùng làm việc thêm 10% mỗi phía; chuyển bbox về tọa độ vùng
   làm việc; chạy GrabCut 3 vòng với seed cố định. Giữ các pixel `GC_FGD` hoặc
   `GC_PR_FGD`, cắt mask về đúng ROI.
5. Nếu GrabCut lỗi hoặc mask rỗng/gần rỗng (`coverage < 0,005` sau resize):
   giữ **toàn bộ ROI gốc**, mask toàn `255`, ghi trạng thái
   `fallback_empty_mask` hoặc `fallback_grabcut_error`.
6. Chạy Gaussian Blur `3×3` rồi CLAHE trên kênh `L` của Lab; chuyển lại BGR.
7. Giữ tỷ lệ khi resize (mask dùng nội suy láng giềng gần nhất), căn giữa và
   đệm `0` tới `128×128`; mọi pixel ngoài mask và vùng đệm đặt về `0`.

### Hình minh họa từng bước (ảnh train ID 1564 — Brown Creeper)

![Các bước tiền xử lý ảnh ID 1564](../reports/figures/pipeline_steps_id1564.png)

Ảnh gốc `337×500`, bbox `(127, 55, 112, 398)` → ROI `112×398`. GrabCut giữ
`22.532 / 44.576` pixel tiền cảnh trong ROI; sau Blur + CLAHE, ảnh được thu về
`36×128` rồi đệm hai bên thành `128×128` (giữ nguyên tỷ lệ cơ thể). Đầu, mỏ,
cánh, đuôi và màu lông chính đều còn rõ; nền cây được loại bỏ.

### Ví dụ GrabCut không dùng được (ảnh train ID 179 — Groove billed Ani)

![Ví dụ fallback GrabCut ID 179](../reports/figures/grabcut_fallback_id179.png)

Ảnh `500×372`, bbox `(214, 30, 151, 327)`. GrabCut sau 3 vòng trả về mask
rỗng hoàn toàn (`0 / 49.377` pixel tiền cảnh). Pipeline chuyển sang
`fallback_empty_mask`: giữ toàn ROI gốc, mask toàn `255`, ảnh cuối vẫn giữ
được chim nhưng còn cả nền cây xung quanh. Đây là đánh đổi có chủ đích để
không mất chim và không tạo vector 0.

Ngoài ra ID `272` (Crested Auklet, `500×375`) là ca `fallback_full_frame` duy
nhất: bbox phủ toàn ảnh nên GrabCut không có mẫu nền; ảnh được giữ nguyên ROI
và đệm trên/dưới do tỷ lệ khác vuông.

## 3. Giải thích HSV, HOG, LBP và phép tính số chiều

Vector đặc trưng có **2.316 chiều**, kiểu `float32`, ghép theo thứ tự cố định
khai báo duy nhất tại `src/features.py::FEATURE_SLICES`:

| Khối | Cột | Số chiều | Phép tính | Vai trò |
| --- | --- | ---: | --- | --- |
| HSV | `0:512` | 512 | `8 × 8 × 8` | Màu lông |
| HOG | `512:2276` | 1.764 | `7 × 7 × 2 × 2 × 9` | Đường nét / hình dáng |
| LBP | `2276:2316` | 40 | `4 × 10` | Kết cấu lông |
| **Tổng** | `0:2316` | **2.316** | `512 + 1764 + 40` | |

### HSV — 512 chiều (`0:512`)

- Chuyển ảnh tiền xử lý từ BGR sang HSV bằng `cv2.COLOR_BGR2HSV`.
- Tính histogram 3 chiều với `8` khoảng cho mỗi kênh: H trong `[0, 180)`,
  S và V trong `[0, 256)` → `8 × 8 × 8 = 512` ô.
- Chỉ tính trên các pixel hợp lệ `mask > 0` (vùng chim); chuẩn hóa L1 để tổng
  vector con bằng `1.0` (nếu không có pixel hợp lệ thì trả `512` số `0`).
- Nhờ chuẩn hóa L1, màu lông chiếm tỷ trọng ổn định dù kích thước vùng chim khác nhau.
- Flatten theo thứ tự C (H thay đổi chậm nhất, V nhanh nhất).

### HOG — 1.764 chiều (`512:2276`)

- Chuyển ảnh sang ảnh xám (`cv2.COLOR_BGR2GRAY`), dùng toàn bộ ảnh `128×128`
  (không phụ thuộc mask; vùng đệm `0` vẫn tham gia như biên ảnh).
- Mỗi ô (cell) `16×16` pixel → `128 / 16 = 8` hàng ô và `8` cột ô, tức `8×8`
  ô. Mỗi khối (block) gồm `2×2` ô, trượt bước `1` ô theo mỗi chiều →
  `(8 - 1) × (8 - 1) = 7 × 7 = 49` khối.
- Mỗi ô có `9` hướng gradient; chuẩn hóa L2-Hys trong từng khối. Một khối có
  `2 × 2 × 9 = 36` giá trị → `49 × 36 = 1.764` chiều.
- Phép tính: `7 × 7 × 2 × 2 × 9 = 1.764`.
- Mô tả đường viền đầu/mỏ, cánh, đuôi và tư thế chim.

### LBP — 40 chiều (`2276:2316`)

- Tính LBP trên ảnh xám `uint8` với `P = 8` điểm lân cận, bán kính `R = 1`,
  phương thức `uniform` → `P + 2 = 10` mức (`0..9`).
- Chia ảnh `128×128` thành lưới `2×2` vùng (mỗi vùng `64×64`), theo thứ tự
  trái → phải, trên → dưới.
- Với mỗi vùng, lấy các mã LBP tại các pixel hợp lệ `mask > 0`, lập histogram
  `10` mức và chuẩn hóa L1. Vùng không có pixel hợp lệ nhận đúng `10` số `0`.
- Phép tính: `2 × 2 × 10 = 40` chiều.
- Mô tả kết cấu lông (vân, sọc, đốm) và giúp phân biệt chim tối màu với nền.

## 4. Thời gian xử lý và số ca phải dùng ROI gốc

Chạy toàn bộ 11.787 ảnh một tiến trình (`.venv`, Python 3.12.6, NumPy 2.5.5,
OpenCV 5.1.0, scikit-image 0.26.0, pandas 3.1.2) hết **7.865,6 giây
(131,09 phút ≈ 2 giờ 11 phút)**; thời gian tường `7.868,5` giây.

### Thời gian theo công đoạn

| Công đoạn | Trung bình (ms) | Trung vị (ms) | p95 (ms) | Lớn nhất (ms) | Tổng (giây) | Tỷ trọng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `load_image` | 17,8 | 16,2 | 25,5 | 607,0 | 210,1 | 2,67% |
| `preprocess_image` (GrabCut + Blur + CLAHE + resize) | 638,0 | 378,7 | 2.267,2 | 11.874,7 | 7.520,6 | 95,61% |
| `extract_features` (HSV + HOG + LBP) | 6,2 | 5,4 | 7,7 | 607,9 | 73,6 | 0,94% |
| `save_png` | 5,2 | 3,3 | 12,1 | 630,5 | 61,3 | 0,78% |
| **Tổng / ảnh** | **667,3** | **406,7** | **2.328,9** | **11.900,5** | **7.865,6** | **100%** |

- Train: 6.382,2 giây (trung bình 676,9 ms/ảnh); Test: 1.483,4 giây (trung bình
  629,1 ms/ảnh).
- GrabCut chiếm phần lớn thời gian. Một số ảnh rất chậm: ID `3998` (11,9 s),
  `8960` (10,7 s), `150` (9,0 s), `6217` (8,4 s), `4119` (8,1 s).
- Bảng đầy đủ: [timing_summary.csv](../reports/tables/timing_summary.csv),
  [timing_by_split.csv](../reports/tables/timing_by_split.csv),
  [timing_by_status.csv](../reports/tables/timing_by_status.csv).

### Trạng thái tách nền và fallback

| Trạng thái | Train | Test | Tổng | Tỷ lệ |
| --- | ---: | ---: | ---: | ---: |
| `grabcut_ok` | 9.112 | 2.281 | 11.393 | 96,66% |
| `fallback_empty_mask` | 316 | 77 | 393 | 3,33% |
| `fallback_full_frame` | 1 | 0 | 1 | 0,01% |
| `fallback_grabcut_error` | 0 | 0 | 0 | 0% |
| **Tổng** | **9.429** | **2.358** | **11.787** | **100%** |
| Trong đó phải dùng ROI gốc (fallback) | 317 | 77 | **394** | **3,34%** |

Danh sách toàn bộ 394 ca fallback (kèm `split`, `image_id`, `class_id`,
`class_name`, `status`, `rel_path`):
[fallback_cases.csv](../reports/tables/fallback_cases.csv). Bảng tổng hợp:
[status_summary.csv](../reports/tables/status_summary.csv).

## 5. Hướng dẫn sử dụng và tái tạo

```powershell
# Cài môi trường (đã khóa phiên bản theo lần chạy toàn bộ)
python -m pip install -r requirements.txt

# Chạy lại toàn bộ (ghi staging rồi công bố; lỗi không ghi đè đầu ra cũ)
python scripts/build_features.py

# Kiểm tra đọc lại đầu ra và đối chiếu CSV
python scripts/verify_features.py --recheck all --report reports/tables/verification_summary.json

# Sinh lại hình/bảng báo cáo
python scripts/make_report.py

# Kiểm thử đơn vị
pytest -q
```

Ghi chú bàn giao cho các phần tiếp theo:

- **Huy (web/dự đoán):** dùng `src.preprocessing.load_image_bgr()` →
  `preprocess_image(bgr, bbox)` → `src.features.extract_features(image, mask)`;
  truyền bbox theo tọa độ ảnh gốc đã kẹp biên. Vector web phải khớp vector
  batch trong sai số `atol = 1e-6`.
- **Sáng (Scaler/IG/PCA):** đọc `data/features/X_train.npy`, `y_train.npy`,
  `X_test.npy`, `y_test.npy`; không chuẩn hóa lại train/test lẫn nhau.
- **Đăng (đối chứng từng khối):** dùng `FEATURE_SLICES` trong
  `src/features.py` hoặc `feature_spec.json` để tách HSV `0:512`,
  HOG `512:2276`, LBP `2276:2316`; đối chiếu ảnh qua `index.csv` (không dùng
  `image_id - 1`).

### Hạn chế cần lưu ý

- 394 ảnh fallback giữ nguyên ROI gốc nên còn nền xung quanh; mask toàn `255`
  đánh dấu cả vùng đó là hợp lệ.
- Một số ảnh chim nhỏ/mảnh (đặc biệt chim bay xa) có mask thưa; HSV và LBP chỉ
  dựa trên ít pixel hợp lệ, tín hiệu hình dạng yếu hơn.
- Trường hợp mask GrabCut chỉ còn vài pixel lẻ được xử lý bằng ngưỡng
  `MIN_FOREGROUND_FRACTION = 0.005` để tránh ảnh gần như toàn đen.
- HOG không dùng mask nên vùng đệm `0` vẫn tạo gradient ở viền ảnh; đây là
  hành vi đã thống nhất trong `feature_spec.json`.
