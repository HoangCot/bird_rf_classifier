"""Trích xuất đặc trưng HSV, HOG và LBP từ ảnh 128x128 đã tiền xử lý.

Mỗi ảnh BGR ``uint8`` ``(128, 128, 3)`` cùng mặt nạ ``uint8`` ``(128, 128)``
(``255`` = chim / hợp lệ, ``0`` = nền hoặc vùng đệm) được đổi thành một vector
``float32`` dài **2316**:

============  ======  =======================  =============================================
Khối          Cột     Số chiều                 Cách tính
============  ======  =======================  =============================================
HSV (màu)     0:512   512                      histogram 3D 8x8x8 trên vùng mask hợp lệ, L1
HOG (hình)    512:2276  1764                   ảnh xám, ô 16x16, khối 2x2 ô, 9 hướng, L2-Hys
LBP (kết cấu) 2276:2316  40                     LBP uniform (8 điểm, bán kính 1), lưới 2x2
============  ======  =======================  =============================================

Các khoảng cột được khai báo duy nhất ở ``FEATURE_SLICES`` để các thành viên
khác (ví dụ phần đánh giá của Đăng) có thể tách và đối chứng từng khối.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from .preprocessing import TARGET_SIZE

# ---- Tham số cố định của pipeline (mục 4 trong tài liệu kế hoạch) ----
HSV_BINS = (8, 8, 8)
HSV_RANGES = (0, 180, 0, 256, 0, 256)
HSV_DIM = 512

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"
HOG_DIM = 1764

LBP_NUM_POINTS = 8
LBP_RADIUS = 1
LBP_METHOD = "uniform"
LBP_LEVELS = 10
LBP_GRID_ROWS = 2
LBP_GRID_COLS = 2
LBP_DIM = 40

FEATURE_DIM = 2316

# ---- Quy ước cột duy nhất cho toàn bộ vector ----
HSV_SLICE = slice(0, HSV_DIM)
HOG_SLICE = slice(HSV_SLICE.stop, HSV_SLICE.stop + HOG_DIM)
LBP_SLICE = slice(HOG_SLICE.stop, HOG_SLICE.stop + LBP_DIM)
FEATURE_SLICES: dict[str, slice] = {
    "hsv": HSV_SLICE,
    "hog": HOG_SLICE,
    "lbp": LBP_SLICE,
}

__all__ = [
    "FEATURE_DIM",
    "FEATURE_SLICES",
    "HSV_DIM",
    "HOG_DIM",
    "LBP_DIM",
    "HSV_SLICE",
    "HOG_SLICE",
    "LBP_SLICE",
    "extract_features",
    "extract_hsv_features",
    "extract_hog_features",
    "extract_lbp_features",
    "split_feature_vector",
]


def _validate_image(image_bgr: np.ndarray) -> None:
    if not isinstance(image_bgr, np.ndarray):
        raise ValueError("image_bgr phải là numpy.ndarray, nhận được "
                         f"{type(image_bgr).__name__}.")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"image_bgr phải có dtype uint8, nhận được {image_bgr.dtype}.")
    if image_bgr.shape != (TARGET_SIZE, TARGET_SIZE, 3):
        raise ValueError(
            f"image_bgr phải có shape ({TARGET_SIZE}, {TARGET_SIZE}, 3), "
            f"nhận được {image_bgr.shape}."
        )


def _validate_mask(mask: np.ndarray) -> None:
    if not isinstance(mask, np.ndarray):
        raise ValueError(f"mask phải là numpy.ndarray, nhận được {type(mask).__name__}.")
    if mask.dtype != np.uint8:
        raise ValueError(f"mask phải có dtype uint8, nhận được {mask.dtype}.")
    if mask.shape != (TARGET_SIZE, TARGET_SIZE):
        raise ValueError(
            f"mask phải có shape ({TARGET_SIZE}, {TARGET_SIZE}), nhận được {mask.shape}."
        )
    if not np.all((mask == 0) | (mask == 255)):
        raise ValueError("mask phải là mặt nạ nhị phân chỉ chứa giá trị 0 hoặc 255.")


def _hsv_from_bgr(image_bgr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """HSV histogram 8x8x8 trên các điểm hợp lệ, chuẩn hóa L1 (thứ tự C)."""
    if not np.any(valid):
        return np.zeros(HSV_DIM, dtype=np.float32)

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    cv_mask = (valid.astype(np.uint8) * 255)
    hist = cv2.calcHist(
        [hsv],
        channels=[0, 1, 2],
        mask=cv_mask,
        histSize=list(HSV_BINS),
        ranges=list(HSV_RANGES),
    )
    total = float(hist.sum(dtype=np.float64))
    if total <= 0.0:
        return np.zeros(HSV_DIM, dtype=np.float32)

    hist = hist.astype(np.float64) / total
    return np.ascontiguousarray(hist.reshape(-1), dtype=np.float32)


def _hog_from_gray(gray: np.ndarray) -> np.ndarray:
    """HOG: ô 16x16, khối 2x2 ô, 9 hướng, chuẩn hóa L2-Hys."""
    vector = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        feature_vector=True,
    )
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    if vector.size != HOG_DIM:
        raise RuntimeError(f"HOG phải có {HOG_DIM} chiều, nhận được {vector.size}.")
    return vector


def _lbp_from_gray(gray: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """LBP uniform, chia lưới 2x2 (trái->phải, trên->dưới), mỗi vùng 10 mức L1."""
    codes = local_binary_pattern(
        gray,
        P=LBP_NUM_POINTS,
        R=LBP_RADIUS,
        method=LBP_METHOD,
    )
    codes = np.rint(codes).astype(np.intp)

    if TARGET_SIZE % LBP_GRID_ROWS != 0 or TARGET_SIZE % LBP_GRID_COLS != 0:
        raise RuntimeError("Kích thước ảnh không chia hết cho lưới LBP.")
    region_h = TARGET_SIZE // LBP_GRID_ROWS
    region_w = TARGET_SIZE // LBP_GRID_COLS

    hist = np.zeros((LBP_GRID_ROWS, LBP_GRID_COLS, LBP_LEVELS), dtype=np.float64)
    for row in range(LBP_GRID_ROWS):
        r0, r1 = row * region_h, (row + 1) * region_h
        for col in range(LBP_GRID_COLS):
            c0, c1 = col * region_w, (col + 1) * region_w
            region_valid = valid[r0:r1, c0:c1]
            if not np.any(region_valid):
                continue
            region_codes = codes[r0:r1, c0:c1][region_valid]
            counts = np.bincount(region_codes, minlength=LBP_LEVELS)
            if counts.size != LBP_LEVELS:
                raise RuntimeError(
                    f"Mã LBP nằm ngoài {LBP_LEVELS} mức [0, {LBP_LEVELS - 1}]."
                )
            hist[row, col] = counts / float(counts.sum())

    return hist.reshape(-1).astype(np.float32)


def extract_hsv_features(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Khối HSV 512 chiều: histogram BGR->HSV 8x8x8 trên vùng mask, L1."""
    _validate_image(image_bgr)
    _validate_mask(mask)
    return _hsv_from_bgr(image_bgr, mask > 0)


def extract_hog_features(image_bgr: np.ndarray) -> np.ndarray:
    """Khối HOG 1764 chiều trên ảnh xám (không phụ thuộc mask)."""
    _validate_image(image_bgr)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return _hog_from_gray(gray)


def extract_lbp_features(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Khối LBP 40 chiều: 4 vùng x 10 mức uniform, L1 trên điểm hợp lệ."""
    _validate_image(image_bgr)
    _validate_mask(mask)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return _lbp_from_gray(gray, mask > 0)


def extract_features(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Ghép 3 khối thành vector ``float32`` dài 2316 theo thứ tự HSV, HOG, LBP.

    Tham số:
    - ``image_bgr``: ảnh BGR ``uint8`` shape ``(128, 128, 3)`` (đầu ra
      :func:`src.preprocessing.preprocess_image`).
    - ``mask``: mặt nạ nhị phân ``uint8`` shape ``(128, 128)``, ``255`` = chim /
      hợp lệ, ``0`` = nền hoặc vùng đệm.

    Trả về mảng ``float32`` shape ``(2316,)``, mọi giá trị hữu hạn:
    ``HSV_SLICE`` (512) + ``HOG_SLICE`` (1764) + ``LBP_SLICE`` (40).
    """
    _validate_image(image_bgr)
    _validate_mask(mask)
    valid = mask > 0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    hsv_vector = _hsv_from_bgr(image_bgr, valid)
    hog_vector = _hog_from_gray(gray)
    lbp_vector = _lbp_from_gray(gray, valid)

    vector = np.concatenate((hsv_vector, hog_vector, lbp_vector)).astype(
        np.float32, copy=False
    )
    if vector.shape != (FEATURE_DIM,):
        raise RuntimeError(
            f"Vector đặc trưng phải có shape ({FEATURE_DIM},), nhận được {vector.shape}."
        )
    if not np.isfinite(vector).all():
        raise RuntimeError("Vector đặc trưng chứa giá trị không hữu hạn.")
    return vector


def split_feature_vector(vector: np.ndarray) -> dict[str, np.ndarray]:
    """Tách vector 2316 chiều thành 3 khối theo ``FEATURE_SLICES``.

    Dùng cho đối chứng từng nhóm đặc trưng; các mảng trả về là view của
    ``vector`` (không sao chép dữ liệu).
    """
    arr = np.asarray(vector)
    if arr.shape != (FEATURE_DIM,):
        raise ValueError(
            f"vector phải có shape ({FEATURE_DIM},), nhận được {arr.shape}."
        )
    return {name: arr[sl] for name, sl in FEATURE_SLICES.items()}
