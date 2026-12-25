"""Nạp ảnh, tách nền và chuẩn hóa ROI cho pipeline nhận diện chim.

Mỗi ảnh BGR cùng khung bao ``(x, y, w, h)`` (tọa độ trên ảnh gốc, đã kẹp biên
theo ``clean_step3.py``) được đưa về:

- ảnh BGR ``uint8`` kích thước ``(128, 128, 3)``, giữ tỷ lệ và đệm nền 0;
- mặt nạ nhị phân ``uint8`` kích thước ``(128, 128)``, giá trị ``255`` là chim
  (vùng hợp lệ) và ``0`` là nền/vùng đệm;
- trạng thái tách nền để ghi log (xem các hằng ``STATUS_*``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple, Sequence

import cv2
import numpy as np

# Tham số cố định của pipeline (docs/ke-hoach-tien-xu-ly-va-trich-xuat-dac-trung.md)
TARGET_SIZE = 128
ROI_EXPAND_RATIO = 0.10
GRABCUT_ITERATIONS = 3
GRABCUT_SEED = 42
GAUSSIAN_KERNEL = (3, 3)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
# Mặt nạ GrabCut có tỷ lệ tiền cảnh sau resize dưới ngưỡng này được coi là
# rỗng/không dùng được và chuyển sang fallback giữ ROI gốc (toàn ROI hợp lệ).
MIN_FOREGROUND_FRACTION = 0.005

# Giá trị cột "status" trả về từ preprocess_image()
STATUS_GRABCUT_OK = "grabcut_ok"
STATUS_FALLBACK_FULL_FRAME = "fallback_full_frame"
STATUS_FALLBACK_EMPTY_MASK = "fallback_empty_mask"
STATUS_FALLBACK_GRABCUT_ERROR = "fallback_grabcut_error"

__all__ = [
    "load_image_bgr",
    "preprocess_image",
    "PreprocessResult",
    "TARGET_SIZE",
    "MIN_FOREGROUND_FRACTION",
    "STATUS_GRABCUT_OK",
    "STATUS_FALLBACK_FULL_FRAME",
    "STATUS_FALLBACK_EMPTY_MASK",
    "STATUS_FALLBACK_GRABCUT_ERROR",
]


class PreprocessResult(NamedTuple):
    """Kết quả của một ảnh sau khi tiền xử lý.

    Có thể unpack như tuple: ``image_bgr, mask, status = preprocess_image(...)``.
    """

    image: np.ndarray  # uint8, (128, 128, 3), BGR
    mask: np.ndarray  # uint8, (128, 128), 0/255
    status: str


def _to_bgr_uint8(image: np.ndarray, label: str) -> np.ndarray:
    """Đưa ảnh đã giải mã (xám / RGB / RGBA / BGRA) về BGR uint8 3 kênh."""
    if image.dtype != np.uint8:
        if image.dtype == np.uint16:
            image = np.rint(image.astype(np.float32) / 257.0).astype(np.uint8)
        else:
            raise ValueError(
                f"Ảnh {label} có kiểu dữ liệu {image.dtype} không được hỗ trợ "
                "(chỉ hỗ trợ uint8/uint16)."
            )

    if image.ndim == 2:
        image = image[:, :, None]

    if image.ndim != 3:
        raise ValueError(f"Ảnh {label} có số chiều không hợp lệ: shape={image.shape}")

    channels = image.shape[2]
    if channels == 1:
        bgr = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif channels == 2:
        # Ví dụ PNG xám + alpha (LA): bỏ kênh alpha, giữ kênh xám.
        bgr = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif channels == 3:
        bgr = image
    elif channels == 4:
        # BGRA -> BGR (bỏ kênh alpha, giữ nguyên giá trị màu).
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        raise ValueError(f"Ảnh {label} có {channels} kênh, không hỗ trợ.")

    return np.ascontiguousarray(bgr, dtype=np.uint8)


def load_image_bgr(source: str | os.PathLike | bytes | bytearray | memoryview | object) -> np.ndarray:
    """Nạp ảnh từ đường dẫn hoặc dữ liệu tải lên và trả về BGR ``uint8`` 3 kênh.

    Tham số ``source`` có thể là:
    - đường dẫn file (``str`` hoặc ``os.PathLike``);
    - ``bytes`` / ``bytearray`` / ``memoryview`` của file ảnh;
    - file-like object có phương thức ``.read()`` (ví dụ file upload trên web).

    Ảnh xám 1 kênh, ảnh xám + alpha, ảnh 3 kênh và ảnh 4 kênh (RGBA/BGRA) đều
    được đưa về BGR 3 kênh. Ảnh thiếu hoặc không giải mã được là lỗi đầu vào.
    """
    label = "<uploaded>"
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        label = str(path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file ảnh: {label}")
        data = np.fromfile(path, dtype=np.uint8)
    elif isinstance(source, (bytes, bytearray, memoryview)):
        data = np.frombuffer(source, dtype=np.uint8)
    elif hasattr(source, "read"):
        label = str(getattr(source, "name", label))
        raw = source.read()
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise TypeError(f"Dữ liệu đọc từ {label} phải là bytes, nhận được {type(raw).__name__}.")
        data = np.frombuffer(raw, dtype=np.uint8)
    else:
        raise TypeError(
            "source phải là đường dẫn, bytes/bytearray/memoryview hoặc file-like có .read(); "
            f"nhận được {type(source).__name__}."
        )

    if data.size == 0:
        raise ValueError(f"Dữ liệu ảnh rỗng: {label}")

    try:
        decoded = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError(f"Không thể giải mã ảnh {label}: {exc}") from exc

    if decoded is None or decoded.size == 0:
        raise ValueError(f"Không thể giải mã ảnh {label} (không phải file ảnh hợp lệ).")

    return _to_bgr_uint8(decoded, label)


def _context(image_id: int | str | None, path: str | os.PathLike | None) -> str:
    parts = []
    if image_id is not None:
        parts.append(f"image_id={image_id}")
    if path is not None:
        parts.append(f"path={path}")
    return f" ({', '.join(parts)})" if parts else ""


def _parse_bbox(
    bbox: Sequence[float], width: int, height: int, ctx: str
) -> tuple[int, int, int, int]:
    """Kiểm tra và đổi bbox ``(x, y, w, h)`` sang tọa độ nửa mở ``(x1, y1, x2, y2)``."""
    try:
        x, y, w, h = (float(v) for v in bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bbox phải có dạng (x, y, w, h){ctx}") from exc

    if not all(np.isfinite(v) for v in (x, y, w, h)):
        raise ValueError(f"bbox chứa giá trị không hữu hạn: {(x, y, w, h)}{ctx}")
    if w <= 0 or h <= 0:
        raise ValueError(f"bbox rỗng hoặc có kích thước không dương: {(x, y, w, h)}{ctx}")
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError(
            f"bbox {(x, y, w, h)} vượt biên ảnh {width}x{height}{ctx}"
        )

    x1, y1 = int(round(x)), int(round(y))
    x2, y2 = int(round(x + w)), int(round(y + h))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox rỗng sau khi làm tròn: {(x1, y1, x2, y2)}{ctx}")
    return x1, y1, x2, y2


def _grabcut_roi_mask(
    bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int
) -> np.ndarray:
    """Chạy GrabCut trên vùng nới 10% mỗi phía, trả về mask bool đúng kích thước ROI."""
    height, width = bgr.shape[:2]
    box_w, box_h = x2 - x1, y2 - y1

    pad_x = max(1, int(round(box_w * ROI_EXPAND_RATIO)))
    pad_y = max(1, int(round(box_h * ROI_EXPAND_RATIO)))
    wx1 = max(0, x1 - pad_x)
    wy1 = max(0, y1 - pad_y)
    wx2 = min(width, x2 + pad_x)
    wy2 = min(height, y2 + pad_y)

    work = np.ascontiguousarray(bgr[wy1:wy2, wx1:wx2])
    rect = (x1 - wx1, y1 - wy1, box_w, box_h)

    gc_mask = np.zeros(work.shape[:2], dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    # GrabCut dùng RNG nội bộ; cố định seed để cùng ảnh + bbox cho cùng kết quả.
    cv2.setRNGSeed(GRABCUT_SEED)
    result = cv2.grabCut(
        work,
        gc_mask,
        rect,
        bgd_model,
        fgd_model,
        GRABCUT_ITERATIONS,
        cv2.GC_INIT_WITH_RECT,
    )
    # Một số bản OpenCV trả về (mask, bgdModel, fgdModel); bản khác sửa mask tại chỗ.
    if isinstance(result, tuple) and result and isinstance(result[0], np.ndarray):
        if result[0].shape == gc_mask.shape:
            gc_mask = result[0]

    # Giữ điểm chắc chắn là chim (GC_FGD) hoặc có khả năng là chim (GC_PR_FGD).
    foreground = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)

    # Cắt mask từ vùng làm việc về đúng ROI ban đầu.
    ox, oy = x1 - wx1, y1 - wy1
    return foreground[oy : oy + box_h, ox : ox + box_w]


def _smooth_and_enhance(roi_bgr: np.ndarray) -> np.ndarray:
    """Gaussian Blur 3x3 rồi CLAHE trên kênh L của Lab, trả về BGR."""
    blurred = cv2.GaussianBlur(roi_bgr, GAUSSIAN_KERNEL, 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE
    )
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _resize_and_pad(
    roi_bgr: np.ndarray, roi_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Giữ tỷ lệ, căn giữa và đệm tới 128x128; nền và vùng đệm đặt về 0."""
    roi_h, roi_w = roi_bgr.shape[:2]
    scale = min(TARGET_SIZE / roi_w, TARGET_SIZE / roi_h)
    new_w = max(1, min(TARGET_SIZE, int(round(roi_w * scale))))
    new_h = max(1, min(TARGET_SIZE, int(round(roi_h * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_bgr = cv2.resize(roi_bgr, (new_w, new_h), interpolation=interp)
    resized_mask = cv2.resize(roi_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    resized_mask = np.where(resized_mask > 0, 255, 0).astype(np.uint8)

    out_bgr = np.zeros((TARGET_SIZE, TARGET_SIZE, 3), dtype=np.uint8)
    out_mask = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.uint8)

    x0 = (TARGET_SIZE - new_w) // 2
    y0 = (TARGET_SIZE - new_h) // 2
    out_bgr[y0 : y0 + new_h, x0 : x0 + new_w] = resized_bgr
    out_mask[y0 : y0 + new_h, x0 : x0 + new_w] = resized_mask

    # Nền (mask = 0) và phần đệm (mask = 0) đều về 0.
    out_bgr[out_mask == 0] = 0
    return out_bgr, out_mask


def preprocess_image(
    bgr: np.ndarray,
    bbox: Sequence[float],
    *,
    image_id: int | str | None = None,
    path: str | os.PathLike | None = None,
    expected_size: tuple[int, int] | None = None,
) -> PreprocessResult:
    """Tiền xử lý một ảnh BGR và bbox thành ảnh 128x128, mask và trạng thái.

    Tham số:
    - ``bgr``: ảnh BGR ``uint8`` 3 kênh (lấy từ :func:`load_image_bgr`).
    - ``bbox``: ``(x, y, w, h)`` theo tọa độ ảnh gốc (đã kẹp biên, cạnh phải/dưới
      được phép chạm biên ảnh; không trừ thêm 1).
    - ``image_id``, ``path``: chỉ dùng để chèn vào thông báo lỗi (và log).
    - ``expected_size``: ``(width, height)`` đọc từ CSV để đối chiếu trước khi cắt.

    Luồng xử lý:
    1. Kiểm tra ảnh, kích thước và bbox; bbox rỗng / vượt biên / sai kích thước
       ảnh là lỗi đầu vào.
    2. Nếu bbox phủ toàn ảnh: bỏ qua GrabCut, giữ ROI gốc, mask toàn 255.
    3. Ngược lại: nới vùng làm việc 10% mỗi phía, chạy GrabCut 3 vòng với seed
       cố định; giữ điểm chắc chắn / có khả năng là chim rồi cắt về đúng ROI.
       Nếu GrabCut lỗi hoặc mask rỗng/gần rỗng (tỷ lệ tiền cảnh sau resize dưới
       ``MIN_FOREGROUND_FRACTION``): giữ ROI gốc, mask toàn 255, ghi lý do.
    4. Gaussian Blur 3x3 + CLAHE (L của Lab, clipLimit=2.0, lưới 8x8).
    5. Giữ tỷ lệ, căn giữa, đệm tới 128x128 (mặt nạ dùng nội suy láng giềng gần
       nhất); nền và vùng đệm đặt về 0.

    Trả về :class:`PreprocessResult` gồm ảnh BGR ``uint8`` ``(128, 128, 3)``,
    mask ``uint8`` ``(128, 128)`` với 255 = chim, 0 = nền/đệm và ``status``.
    """
    ctx = _context(image_id, path)

    if not isinstance(bgr, np.ndarray):
        raise ValueError(f"bgr phải là numpy.ndarray{ctx}")
    if bgr.dtype != np.uint8:
        raise ValueError(f"bgr phải có dtype uint8, nhận được {bgr.dtype}{ctx}")
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"bgr phải có shape (H, W, 3), nhận được {bgr.shape}{ctx}")
    height, width = bgr.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError(f"Kích thước ảnh không hợp lệ: {width}x{height}{ctx}")

    if expected_size is not None:
        try:
            exp_w, exp_h = (int(v) for v in expected_size)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"expected_size phải có dạng (width, height){ctx}") from exc
        if (width, height) != (exp_w, exp_h):
            raise ValueError(
                f"Kích thước ảnh thực {width}x{height} không khớp CSV "
                f"{exp_w}x{exp_h}{ctx}"
            )

    x1, y1, x2, y2 = _parse_bbox(bbox, width, height, ctx)
    roi_bgr = np.ascontiguousarray(bgr[y1:y2, x1:x2])
    box_h, box_w = y2 - y1, x2 - x1

    if x1 == 0 and y1 == 0 and x2 == width and y2 == height:
        # Khung phủ toàn ảnh: GrabCut không có mẫu nền nên giữ nguyên ROI gốc.
        roi_mask = np.full((box_h, box_w), 255, dtype=np.uint8)
        status = STATUS_FALLBACK_FULL_FRAME
    else:
        status = STATUS_GRABCUT_OK
        foreground: np.ndarray | None = None
        try:
            foreground = _grabcut_roi_mask(bgr, x1, y1, x2, y2)
        except cv2.error:
            foreground = None
            status = STATUS_FALLBACK_GRABCUT_ERROR

        if foreground is None:
            roi_mask = np.full((box_h, box_w), 255, dtype=np.uint8)
        elif not foreground.any():
            roi_mask = np.full((box_h, box_w), 255, dtype=np.uint8)
            status = STATUS_FALLBACK_EMPTY_MASK
        else:
            roi_mask = np.where(foreground, 255, 0).astype(np.uint8)

    enhanced = _smooth_and_enhance(roi_bgr)
    out_bgr, out_mask = _resize_and_pad(enhanced, roi_mask)
    if status == STATUS_GRABCUT_OK:
        coverage = float((out_mask > 0).mean())
        if coverage < MIN_FOREGROUND_FRACTION:
            # GrabCut có thể trả về vài pixel lẻ (hoặc mất hẳn sau resize) dù
            # không rỗng hoàn toàn; coi là mask rỗng và giữ toàn ROI gốc.
            roi_mask = np.full((box_h, box_w), 255, dtype=np.uint8)
            status = STATUS_FALLBACK_EMPTY_MASK
            out_bgr, out_mask = _resize_and_pad(enhanced, roi_mask)
    return PreprocessResult(image=out_bgr, mask=out_mask, status=status)
