# Kế hoạch tiền xử lý ảnh và trích xuất đặc trưng

**Huân phụ trách** chuyển mỗi ảnh chim và khung bao thành một vector `(2316,)` kiểu `float32`. Cùng một ảnh và khung bao phải cho kết quả nhất quán khi tạo dữ liệu huấn luyện và khi dự đoán trên web.

**Mốc đầu tiên** là xử lý đúng một ảnh từ đầu đến cuối. Tiếp theo, chạy thử trên 237 ảnh train đại diện để kiểm tra chất lượng tách nền trước khi xử lý toàn bộ tập dữ liệu.

## 1. Điểm xuất phát

- [README](../README.md) mô tả hệ thống nhận diện 200 loài chim bằng Random Forest. Tại commit `c20ac6b`, dự án có các bước làm sạch, metadata và bảng nhãn. Bốn tệp của Huân trong kế hoạch dưới đây đều cần tạo mới.
- [splits.csv](../data/metadata/splits.csv) là danh sách chính thức sau khi loại một ảnh trùng trong 11.788 ảnh gốc. Có **9.429 mẫu train và 2.358 mẫu test**. Mỗi tập đủ 200 lớp. [Bước 5](../scripts/clean_step5.py) đã chia phân tầng với seed 42. Giữ nguyên cột `split` và `class_id` từ 0 đến 199.
- Đọc `dataset/CUB_200_2011/images/<rel_path>`. [Bước 2](../scripts/clean_step2.py) đã đổi đường dẫn của 8 ảnh xám sang bản `*_rgb.jpg`. Không quét thư mục ảnh hoặc đọc lại `orig_rel_path` để lập danh sách.
- Bản dự án hiện tại thiếu thư mục ảnh gốc. Có thể viết và kiểm thử các hàm bằng ảnh giả lập ngay. Đề xuất thêm tùy chọn `--images-dir` nếu bộ ảnh nằm ngoài dự án. Trước khi chạy toàn bộ, kiểm tra đủ 11.787 đường dẫn, kể cả 8 bản RGB.

## 2. Trình tự thực hiện

| Mốc | Việc cần làm | Điều kiện hoàn thành |
| --- | --- | --- |
| 1. Đọc và cắt ảnh | Viết `src/preprocessing.py`. Kiểm tra kích thước, màu sắc, tọa độ và xử lý trường hợp không tách được nền. | Nhận được ảnh BGR `uint8` kích thước `(128, 128, 3)`, mặt nạ `(128, 128)` và trạng thái tách nền. |
| 2. Trích xuất một ảnh | Viết `src/features.py` và kiểm thử từng khối trong `tests/test_features.py`. | Đúng 512, 1.764 và 40 phần tử theo thứ tự HSV, HOG, LBP. Cả vector hữu hạn. |
| 3. Chạy thử | Viết `scripts/build_features.py`. Kiểm tra với CSV nhỏ và ảnh giả lập, sau đó chạy 237 ảnh train ở thư mục đầu ra riêng. | Đối chiếu từng ảnh với nhãn, xem ảnh trước và sau xử lý, ghi thời gian và số lần phải dùng ROI gốc. |
| 4. Chạy toàn bộ | Chốt cấu hình trên train, chạy từng tập, đọc lại các tệp đã lưu và đối chiếu với CSV. | Đủ 11.787 mẫu, đúng thứ tự, không có lỗi đọc ảnh chưa xử lý. Bàn giao dữ liệu và phần báo cáo. |

## 3. Xử lý một ảnh

Phân công đã xác định kích thước ảnh, thứ tự các bước và số chiều từng khối. Các tham số dưới đây là **đề xuất để chạy thử**. Thống nhất với Huy các thư viện cần dùng trong `requirements.txt` gồm NumPy, OpenCV, scikit-image, pandas và pytest cho kiểm thử.

1. `load_image_bgr(source)` nhận đường dẫn hoặc dữ liệu ảnh tải lên, đưa ảnh xám và ảnh có kênh alpha về BGR ba kênh. Với dữ liệu CUB, so khớp chiều rộng và chiều cao thực với CSV trước khi cắt.
2. `preprocess_image(bgr, bbox)` dùng `(x, y, w, h)` theo [bước 3](../scripts/clean_step3.py). Vùng chứa chim (ROI) là `bgr[y:y+h, x:x+w]`. Cho phép cạnh phải và dưới chạm biên ảnh. Không trừ thêm 1. Nếu khung rỗng hoặc kích thước ảnh sai, báo lỗi kèm `image_id` và đường dẫn.
3. Nới vùng làm việc thêm 10% mỗi phía trong giới hạn ảnh. Đổi tọa độ khung gốc sang vùng vừa nới rồi chạy GrabCut 3 vòng với seed cố định. Phần ngoài khung cung cấp mẫu nền. Giữ các điểm chắc chắn hoặc có khả năng là chim, sau đó cắt ảnh và mặt nạ về đúng ROI.
4. Nếu khung phủ toàn ảnh, GrabCut báo lỗi hoặc mặt nạ rỗng, giữ ROI gốc, đánh dấu toàn ROI là hợp lệ và ghi lý do. Ảnh thiếu hoặc không giải mã được là lỗi đầu vào. Không bỏ qua dòng hoặc điền vector 0 để đủ số lượng.
5. Làm mượt ROI bằng Gaussian Blur `3×3`, rồi tăng tương phản cục bộ bằng CLAHE trên kênh sáng L của Lab với `clipLimit=2.0` và lưới `8×8`. Chuyển lại BGR.
6. Trong tập train, 1.004 khung có tỷ lệ rộng/cao dưới 0,5 hoặc trên 2. Để tránh làm biến dạng thân chim, giữ tỷ lệ khi đổi kích thước, căn giữa và đệm tới `128×128`. Dùng cùng tỷ lệ và vị trí cho mặt nạ, chọn nội suy láng giềng gần nhất để giữ giá trị nhị phân. Đặt nền và vùng đệm về 0.

## 4. Cấu hình vector và cách lấy từng khối

`extract_features(image_bgr, mask)` nối ba khối theo bảng. Các khoảng cột dùng quy ước Python, không bao gồm chỉ số cuối.

| Đặc trưng | Cách tính đề xuất | Số chiều | Cột trong X |
| --- | --- | ---: | --- |
| HSV · màu lông | Dùng `cv2.COLOR_BGR2HSV`. Tính histogram ba chiều trên vùng hợp lệ với 8 khoảng mỗi kênh, H trong [0, 180), S và V trong [0, 256). Chuẩn hóa L1. | 8 × 8 × 8 = 512 | `0:512` |
| HOG · đường nét | Ảnh xám, ô 16×16 pixel, khối 2×2 ô, bước 1 ô, 9 hướng, chuẩn hóa L2-Hys. Ảnh có 8×8 ô nên đặt được 7×7 khối. | 7 × 7 × 2 × 2 × 9 = 1.764 | `512:2276` |
| LBP · kết cấu lông | Tính LBP `uniform` trên ảnh xám `uint8` với 8 điểm lân cận, bán kính 1. Chia 2×2 vùng theo thứ tự từ trái qua phải, trên xuống dưới. Mỗi vùng có 10 mức, chuẩn hóa L1 trên các điểm hợp lệ. | 4 × 10 = 40 | `2276:2316` |

Vùng LBP không có điểm hợp lệ nhận 10 số 0. Dùng mặt nạ để phân biệt lông đen với nền. Kiểm tra `shape == (2316,)`, `dtype == np.float32` và `np.isfinite(vector).all()`. Đặt các khoảng cột ở một nơi để Đăng có thể chạy đối chứng từng khối.

## 5. Kiểm thử trước khi chạy toàn bộ

- [x] **Chưa cần dữ liệu gốc.** Tạo ảnh giả lập không vuông, ảnh xám, RGBA, ảnh đồng màu và ảnh có mảng màu đã biết. Kiểm tra thứ tự BGR, cắt đúng pixel, khung sát biên, mặt nạ rỗng, histogram không chia cho 0 và kích thước từng khối.
- [x] **Kiểm tra thứ tự.** Dùng CSV nhỏ có ID không liên tiếp, train/test xen kẽ và một đường dẫn sai. Kiểm tra lỗi có chỉ rõ ảnh và lần chạy lỗi không ghi đè bộ dữ liệu hoàn chỉnh trước đó.
- [x] **Có dữ liệu gốc.** Lấy ID nhỏ nhất của mỗi lớp trong train. Thêm 27 ảnh train đã kẹp biên, 6 ảnh dùng bản RGB, 1 ảnh có khung phủ toàn ảnh và 4 ID `1564, 3675, 7935, 3568`. ID 3727 thuộc hai nhóm nên chỉ lấy một lần. Tổng cộng có 237 ảnh. Giữ tập test ngoài quá trình điều chỉnh tham số.
- [x] **Xem ảnh mẫu.** So sánh ảnh gốc, khung bao, mặt nạ và ảnh cuối. Kiểm tra còn mỏ, cánh, đuôi, màu lông và tỷ lệ cơ thể. Xem riêng mọi trường hợp dùng ROI gốc, ghi số lượng và lý do. Đo thời gian trên mẫu để ước lượng thời gian chạy toàn bộ.

| `image_id` trong train | Điều cần kiểm tra |
| --- | --- |
| 1 | Khung `(60, 27, 325, 304)` cho ROI cao 304, rộng 325 trước khi đổi kích thước. |
| 47 | Sau khi kẹp biên, `x + w = 500` đúng bằng chiều rộng ảnh. |
| 272 | Khung phủ toàn ảnh 500×375. Giữ ROI gốc và ghi lại lý do. |
| 448 | Đọc đúng bản `*_rgb.jpg` một lần. |
| 1564 và 3675 | Kiểm tra khung rất cao và rất rộng. |
| 7935 và 3568 | Kiểm tra khung chiếm khoảng 5% và 99% diện tích ảnh. |

## 6. Đầu ra và bàn giao

Lưu ảnh PNG vào `data/processed/<split>/<image_id>.png`. Nếu tái sử dụng ảnh đã xử lý, lưu kèm mặt nạ riêng. Trong mỗi tập, sắp tăng dần theo `image_id`, ghi vector và nhãn cùng lượt. ID 3340 vắng mặt trong CSV nên không dùng `image_id - 1` làm chỉ số hàng.

| Tệp trong `data/features/` | Kích thước dự kiến | Kiểu |
| --- | --- | --- |
| `X_train.npy` và `y_train.npy` | `(9429, 2316)` và `(9429,)` | `float32` và `int64` |
| `X_test.npy` và `y_test.npy` | `(2358, 2316)` và `(2358,)` | `float32` và `int64` |

Đề xuất lưu thêm `index.csv` gồm `split, row_index, image_id, class_id, status` và `feature_spec.json` ghi tham số, phiên bản thư viện, seed và khoảng cột. Chỉ công bố bộ tệp sau khi đọc lại, kiểm tra đủ lớp, không trùng ID giữa hai tập và từng `y[i]` khớp với hàng tương ứng trong CSV.

- **Hoàng** xác nhận đường dẫn ảnh và metadata. **Huy** dùng chung hai hàm xử lý và trích xuất, truyền ảnh gốc cùng khung chọn theo tọa độ ảnh gốc. Kiểm tra cùng đầu vào qua web và xử lý hàng loạt cho vector khớp trong sai số `atol=1e-6`.
- **Sáng** nhận bốn mảng trước StandardScaler, IG và PCA. **Đăng** nhận quy ước cột và bảng đối chiếu ID để đánh giá từng nhóm đặc trưng và truy ngược ảnh dự đoán sai.
- **Phần báo cáo của Huân** gồm hình minh họa từng bước trên ảnh train, một ví dụ GrabCut không dùng được, giải thích HSV/HOG/LBP và phép tính số chiều, bảng thời gian xử lý cùng số trường hợp phải giữ ROI gốc.
