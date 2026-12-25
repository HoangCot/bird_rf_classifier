"""Kiểm thử tiền xử lý bằng ảnh giả lập (không cần dữ liệu CUB gốc).

Theo mục 5 kế hoạch: thứ tự BGR, cắt đúng pixel, khung sát biên, ảnh xám/RGBA,
mặt nạ rỗng/lỗi GrabCut, full-frame, giữ tỷ lệ và đệm 0.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from src import preprocessing as pp


def _make_bird_rgb(width: int = 200, height: int = 120) -> np.ndarray:
    rgb = np.full((height, width, 3), 230, dtype=np.uint8)
    rgb[:, :, 1] = np.linspace(200, 240, width, dtype=np.uint8)[None, :]
    cv2.ellipse(rgb, (100, 60), (38, 22), 0, 0, 360, (40, 90, 160), -1)
    cv2.circle(rgb, (72, 45), 10, (30, 50, 120), -1)
    cv2.line(rgb, (85, 70), (85, 100), (20, 20, 20), 3)
    cv2.line(rgb, (115, 70), (115, 100), (20, 20, 20), 3)
    return rgb


def test_load_image_bgr_rgb_gray_rgba_buffers_and_errors(tmp_path):
    rgb = _make_bird_rgb(90, 60)
    p_rgb = tmp_path / "rgb.png"
    Image.fromarray(rgb, mode="RGB").save(p_rgb)

    bgr = pp.load_image_bgr(p_rgb)
    assert bgr.shape == (60, 90, 3) and bgr.dtype == np.uint8
    np.testing.assert_array_equal(bgr, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    raw = p_rgb.read_bytes()
    np.testing.assert_array_equal(pp.load_image_bgr(raw), bgr)
    np.testing.assert_array_equal(pp.load_image_bgr(bytearray(raw)), bgr)
    np.testing.assert_array_equal(pp.load_image_bgr(memoryview(raw)), bgr)
    np.testing.assert_array_equal(pp.load_image_bgr(io.BytesIO(raw)), bgr)

    # Thứ tự BGR: đỏ RGB (255,0,0) -> BGR (0,0,255).
    red = np.zeros((10, 12, 3), dtype=np.uint8)
    red[:, :, 0] = 255
    p_red = tmp_path / "red.png"
    Image.fromarray(red, mode="RGB").save(p_red)
    assert pp.load_image_bgr(p_red)[0, 0].tolist() == [0, 0, 255]

    # Ảnh xám L -> BGR 3 kênh bằng nhau.
    gray = np.tile(np.arange(256, dtype=np.uint8), (60, 1))
    p_gray = tmp_path / "gray.png"
    Image.fromarray(gray, mode="L").save(p_gray)
    loaded_gray = pp.load_image_bgr(p_gray)
    assert loaded_gray.shape == (60, 256, 3)
    np.testing.assert_array_equal(loaded_gray[:, :, 0], gray)
    np.testing.assert_array_equal(loaded_gray[:, :, 0], loaded_gray[:, :, 1])
    np.testing.assert_array_equal(loaded_gray[:, :, 1], loaded_gray[:, :, 2])

    # RGBA -> BGR, bỏ kênh alpha (giữ màu).
    rgba = np.zeros((50, 40, 4), dtype=np.uint8)
    rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2], rgba[:, :, 3] = 10, 20, 30, 128
    p_rgba = tmp_path / "rgba.png"
    Image.fromarray(rgba, mode="RGBA").save(p_rgba)
    loaded_rgba = pp.load_image_bgr(p_rgba)
    assert loaded_rgba.shape == (50, 40, 3)
    assert loaded_rgba[0, 0].tolist() == [30, 20, 10]

    with pytest.raises(FileNotFoundError, match="nope.png"):
        pp.load_image_bgr(tmp_path / "nope.png")
    with pytest.raises(ValueError):
        pp.load_image_bgr(b"not an image")
    with pytest.raises(ValueError):
        pp.load_image_bgr(b"")
    with pytest.raises(TypeError):
        pp.load_image_bgr(12345)


def test_preprocess_crops_exact_bbox_pixels_and_allows_image_edges(monkeypatch):
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(150, 200, 3), dtype=np.uint8)

    monkeypatch.setattr(
        pp,
        "_grabcut_roi_mask",
        lambda bgr, x1, y1, x2, y2: np.ones((y2 - y1, x2 - x1), dtype=bool),
    )
    monkeypatch.setattr(pp, "_smooth_and_enhance", lambda roi: roi)

    captured: list[tuple[np.ndarray, np.ndarray]] = []
    original_resize = pp._resize_and_pad

    def wrapped_resize(roi_bgr: np.ndarray, roi_mask: np.ndarray):
        captured.append((roi_bgr.copy(), roi_mask.copy()))
        return original_resize(roi_bgr, roi_mask)

    monkeypatch.setattr(pp, "_resize_and_pad", wrapped_resize)

    res = pp.preprocess_image(image, (10, 5, 20, 10), image_id=11, path="img.png")
    assert res.status == pp.STATUS_GRABCUT_OK
    np.testing.assert_array_equal(captured[0][0], image[5:15, 10:30])
    assert captured[0][0].shape == (10, 20, 3)
    assert np.all(captured[0][1] == 255)
    assert res.image.shape == (128, 128, 3) and res.mask.shape == (128, 128)

    # Cạnh phải/dưới chạm đúng biên ảnh (x+w=200, y+h=150) được phép, không trừ 1.
    res_edge = pp.preprocess_image(image, (180, 140, 20, 10), image_id=12, path="img.png")
    assert res_edge.status == pp.STATUS_GRABCUT_OK
    np.testing.assert_array_equal(captured[1][0], image[140:150, 180:200])


def test_full_frame_fallback_resize_pad_zeros_background_and_mask():
    wide = np.full((120, 200, 3), 100, dtype=np.uint8)
    res = pp.preprocess_image(wide, (0, 0, 200, 120), image_id=21, path="wide.png")

    assert res.status == pp.STATUS_FALLBACK_FULL_FRAME
    assert res.image.shape == (128, 128, 3) and res.image.dtype == np.uint8
    assert res.mask.shape == (128, 128) and res.mask.dtype == np.uint8
    assert set(np.unique(res.mask)).issubset({0, 255})

    # Tỷ lệ 200:120 -> cao 77 px, căn giữa: hàng 25..101 là chim, còn lại đệm 0.
    active_rows = np.where(np.any(res.mask > 0, axis=1))[0]
    assert active_rows.tolist() == list(range(25, 102))
    assert np.all(res.mask[25:102, :] == 255)
    assert np.all(res.mask[:25, :] == 0) and np.all(res.mask[102:, :] == 0)
    assert np.all(res.image[res.mask == 0] == 0)

    # Ảnh vuông full-frame -> mask toàn 255.
    square = np.full((80, 80, 3), 128, dtype=np.uint8)
    res_sq = pp.preprocess_image(square, (0, 0, 80, 80), image_id=22)
    assert res_sq.status == pp.STATUS_FALLBACK_FULL_FRAME
    assert np.all(res_sq.mask == 255)

    # Ảnh siêu dẹt 200x30 -> cao 19 px, căn giữa hàng 54..72.
    thin = np.full((30, 200, 3), 180, dtype=np.uint8)
    res_thin = pp.preprocess_image(thin, (0, 0, 200, 30), image_id=23)
    thin_rows = np.where(np.any(res_thin.mask > 0, axis=1))[0]
    assert thin_rows.tolist() == list(range(54, 73))
    assert np.all(res_thin.image[res_thin.mask == 0] == 0)


def test_grabcut_empty_mask_and_error_fallback_to_full_roi(monkeypatch):
    image = np.full((128, 128, 3), 120, dtype=np.uint8)
    monkeypatch.setattr(
        pp,
        "_grabcut_roi_mask",
        lambda bgr, x1, y1, x2, y2: np.zeros((y2 - y1, x2 - x1), dtype=bool),
    )
    res_empty = pp.preprocess_image(image, (20, 20, 50, 50), image_id=31)
    assert res_empty.status == pp.STATUS_FALLBACK_EMPTY_MASK
    assert res_empty.mask.shape == (128, 128)
    assert np.all(res_empty.mask == 255)  # ROI 50x50 phủ kín 128x128 sau resize
    assert res_empty.image.shape == (128, 128, 3)

    def raise_grabcut(*args, **kwargs):
        raise cv2.error("boom")

    monkeypatch.setattr(pp, "_grabcut_roi_mask", raise_grabcut)
    res_error = pp.preprocess_image(image, (20, 20, 50, 50), image_id=32)
    assert res_error.status == pp.STATUS_FALLBACK_GRABCUT_ERROR
    assert np.all(res_error.mask == 255)
    assert np.isfinite(res_error.image).all()


def test_grabcut_tiny_mask_is_treated_as_empty_and_uses_full_roi(monkeypatch):
    image = np.full((128, 128, 3), 120, dtype=np.uint8)

    def one_pixel_only(bgr, x1, y1, x2, y2):
        fg = np.zeros((y2 - y1, x2 - x1), dtype=bool)
        fg[0, 0] = True
        return fg

    monkeypatch.setattr(pp, "_grabcut_roi_mask", one_pixel_only)
    res = pp.preprocess_image(image, (20, 20, 50, 50), image_id=33)
    assert res.status == pp.STATUS_FALLBACK_EMPTY_MASK
    assert np.all(res.mask == 255)
    assert res.image.shape == (128, 128, 3)

    # Mask đủ lớn (tỷ lệ tiền cảnh >= ngưỡng) vẫn giữ trạng thái grabcut_ok.
    def half_mask(bgr, x1, y1, x2, y2):
        fg = np.zeros((y2 - y1, x2 - x1), dtype=bool)
        fg[:(y2 - y1) // 2, :] = True
        return fg

    monkeypatch.setattr(pp, "_grabcut_roi_mask", half_mask)
    res_ok = pp.preprocess_image(image, (20, 20, 50, 50), image_id=34)
    assert res_ok.status == pp.STATUS_GRABCUT_OK
    assert 0 < (res_ok.mask > 0).mean() < 1


def test_preprocess_deterministic_masks_valid_and_zeroes_background():
    rgb = _make_bird_rgb()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bbox = (50, 30, 100, 60)

    res1 = pp.preprocess_image(bgr, bbox, image_id=1, path="bird.png", expected_size=(200, 120))
    res2 = pp.preprocess_image(bgr, bbox, image_id=1, path="bird.png", expected_size=(200, 120))

    assert res1.status == pp.STATUS_GRABCUT_OK
    assert res1.image.shape == (128, 128, 3) and res1.image.dtype == np.uint8
    assert res1.mask.shape == (128, 128) and res1.mask.dtype == np.uint8
    assert set(np.unique(res1.mask)).issubset({0, 255})
    assert np.any(res1.mask == 255) and np.all(res1.image[res1.mask == 0] == 0)
    np.testing.assert_array_equal(res1.image, res2.image)
    np.testing.assert_array_equal(res1.mask, res2.mask)


@pytest.mark.parametrize(
    "bad_bbox",
    [
        (0, 0, 0, 10),
        (0, 0, 10, 0),
        (-1, 0, 10, 10),
        (195, 0, 10, 10),
        (0, 0, 200, 121),
        (0, 0, float("nan"), 10),
    ],
)
def test_invalid_bboxes_report_context(bad_bbox):
    image = np.zeros((120, 200, 3), dtype=np.uint8)
    with pytest.raises(ValueError) as exc_info:
        pp.preprocess_image(image, bad_bbox, image_id=99, path="bird.png")
    message = str(exc_info.value)
    assert "image_id=99" in message and "bird.png" in message


def test_expected_size_mismatch_and_bad_image_arrays_report_context():
    image = np.zeros((120, 200, 3), dtype=np.uint8)

    with pytest.raises(ValueError) as exc_info:
        pp.preprocess_image(
            image, (0, 0, 10, 10), image_id=100, path="bird.png", expected_size=(100, 100)
        )
    message = str(exc_info.value)
    assert "image_id=100" in message and "200x120" in message and "100x100" in message

    with pytest.raises(ValueError, match="image_id=101"):
        pp.preprocess_image(np.zeros((10, 10), dtype=np.uint8), (0, 0, 5, 5), image_id=101)
    with pytest.raises(ValueError, match="uint8"):
        pp.preprocess_image(
            np.zeros((120, 200, 3), dtype=np.float32), (0, 0, 5, 5), image_id=102
        )
