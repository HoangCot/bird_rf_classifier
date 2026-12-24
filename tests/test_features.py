"""Kiểm thử trích xuất đặc trưng HSV (512) + HOG (1764) + LBP (40) = 2316.

Chỉ dùng ảnh giả lập, không phụ thuộc dữ liệu CUB gốc (mục 5 kế hoạch).
"""

import cv2
import numpy as np
import pytest
from skimage.feature import hog, local_binary_pattern

from src.features import (
    FEATURE_DIM,
    FEATURE_SLICES,
    HOG_DIM,
    HSV_DIM,
    LBP_DIM,
    extract_features,
    extract_hog_features,
    extract_hsv_features,
    extract_lbp_features,
    split_feature_vector,
)

SIZE = 128


def _solid_bgr(color: tuple[int, int, int]) -> np.ndarray:
    img = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    img[:] = color
    return img


def _full_mask() -> np.ndarray:
    return np.full((SIZE, SIZE), 255, dtype=np.uint8)


@pytest.fixture
def random_bgr_mask():
    rng = np.random.default_rng(2024)
    image = rng.integers(0, 256, size=(SIZE, SIZE, 3), dtype=np.uint8)
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[8:120, 8:120] = 255
    return image, mask


# ---------------------------------------------------------------------------
# Bố cục vector và hợp đồng đầu ra
# ---------------------------------------------------------------------------


def test_feature_layout_is_contiguous():
    assert (HSV_DIM, HOG_DIM, LBP_DIM, FEATURE_DIM) == (512, 1764, 40, 2316)
    assert list(FEATURE_SLICES) == ["hsv", "hog", "lbp"]

    expected = {"hsv": 512, "hog": 1764, "lbp": 40}
    cursor = 0
    for name, length in expected.items():
        sl = FEATURE_SLICES[name]
        assert (sl.start, sl.stop) == (cursor, cursor + length)
        cursor = sl.stop
    assert cursor == FEATURE_DIM


def test_extract_features_contract_and_block_concatenation(random_bgr_mask):
    image, mask = random_bgr_mask
    image_copy = image.copy()
    mask_copy = mask.copy()

    vector = extract_features(image, mask)

    assert vector.shape == (2316,)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()
    # Không sửa dữ liệu đầu vào.
    np.testing.assert_array_equal(image, image_copy)
    np.testing.assert_array_equal(mask, mask_copy)

    hsv = extract_hsv_features(image, mask)
    hog_vec = extract_hog_features(image)
    lbp = extract_lbp_features(image, mask)
    assert hsv.shape == (512,) and hog_vec.shape == (1764,) and lbp.shape == (40,)
    assert hsv.dtype == hog_vec.dtype == lbp.dtype == np.float32

    np.testing.assert_array_equal(vector[FEATURE_SLICES["hsv"]], hsv)
    np.testing.assert_array_equal(vector[FEATURE_SLICES["hog"]], hog_vec)
    np.testing.assert_array_equal(vector[FEATURE_SLICES["lbp"]], lbp)
    np.testing.assert_array_equal(vector, np.concatenate([hsv, hog_vec, lbp]))

    blocks = split_feature_vector(vector)
    assert list(blocks) == ["hsv", "hog", "lbp"]
    for name, sl in FEATURE_SLICES.items():
        assert blocks[name].shape == (sl.stop - sl.start,)
        np.testing.assert_array_equal(blocks[name], vector[sl])
        assert np.shares_memory(blocks[name], vector)

    # Cùng đầu vào -> cùng đầu ra (tất định).
    np.testing.assert_array_equal(vector, extract_features(image, mask))

    with pytest.raises(ValueError):
        split_feature_vector(np.zeros(FEATURE_DIM - 1, dtype=np.float32))


# ---------------------------------------------------------------------------
# HSV: 8 x 8 x 8 = 512, histogram trên vùng mask, chuẩn hóa L1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bgr, expected_bins",
    [
        ((0, 0, 255), (0, 7, 7)),  # đỏ: H=0, S=255, V=255
        ((0, 255, 0), (2, 7, 7)),  # lục: H=60 -> khoảng 2
        ((255, 0, 0), (5, 7, 7)),  # lam: H=120 -> khoảng 5
        ((0, 0, 0), (0, 0, 0)),  # đen: V=0
        ((255, 255, 255), (0, 0, 7)),  # trắng: S=0, V=255
    ],
)
def test_hsv_known_colors_land_in_expected_bin(bgr, expected_bins):
    mask = _full_mask()
    hist = extract_hsv_features(_solid_bgr(bgr), mask)

    expected_index = int(np.ravel_multi_index(expected_bins, (8, 8, 8)))
    np.testing.assert_allclose(hist[expected_index], 1.0, atol=1e-6)
    assert np.count_nonzero(hist) == 1
    np.testing.assert_allclose(hist.sum(), 1.0, atol=1e-6)


def test_hsv_ignores_pixels_outside_mask():
    image = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    image[:64] = (0, 0, 255)  # nửa trên đỏ
    image[64:] = (0, 255, 0)  # nửa dưới lục
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[:64, :] = 255  # chỉ lấy nửa trên (đỏ)

    hist = extract_hsv_features(image, mask)

    red_index = int(np.ravel_multi_index((0, 7, 7), (8, 8, 8)))
    green_index = int(np.ravel_multi_index((2, 7, 7), (8, 8, 8)))
    np.testing.assert_allclose(hist[red_index], 1.0, atol=1e-6)
    assert hist[green_index] == 0.0
    np.testing.assert_allclose(hist.sum(), 1.0, atol=1e-6)


def test_hsv_counts_only_valid_pixels_with_l1_normalization():
    image = _solid_bgr((0, 0, 255))  # toàn đỏ
    image[64, 0] = (0, 255, 0)  # một điểm lục
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    # 3 điểm đỏ hợp lệ + 1 điểm lục hợp lệ
    mask[0, 0] = 255
    mask[0, 1] = 255
    mask[0, 2] = 255
    mask[64, 0] = 255

    hist = extract_hsv_features(image, mask)

    red_index = int(np.ravel_multi_index((0, 7, 7), (8, 8, 8)))
    green_index = int(np.ravel_multi_index((2, 7, 7), (8, 8, 8)))
    np.testing.assert_allclose(hist[red_index], 0.75, atol=1e-6)
    np.testing.assert_allclose(hist[green_index], 0.25, atol=1e-6)
    assert np.count_nonzero(hist) == 2
    np.testing.assert_allclose(hist.sum(), 1.0, atol=1e-6)


def test_hsv_empty_mask_returns_zeros_without_division_by_zero():
    image = _solid_bgr((0, 0, 255))
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)

    hist = extract_hsv_features(image, mask)

    assert hist.shape == (512,)
    assert hist.dtype == np.float32
    assert np.isfinite(hist).all()
    assert np.all(hist == 0)


# ---------------------------------------------------------------------------
# HOG: 7 x 7 khối x 2 x 2 ô x 9 hướng = 1764
# ---------------------------------------------------------------------------


def test_hog_constant_image_is_all_zeros():
    image = _solid_bgr((100, 100, 100))
    vector = extract_hog_features(image)

    assert vector.shape == (1764,)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()
    assert np.all(vector == 0)


def test_hog_matches_reference_and_blocks_are_l2_hys_normalized(random_bgr_mask):
    image, _ = random_bgr_mask
    vector = extract_hog_features(image)

    assert vector.shape == (1764,)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()
    assert np.any(vector != 0)

    # Đối chứng với tham số ghi trong kế hoạch (cùng skimage.feature.hog).
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    reference = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    np.testing.assert_allclose(vector, reference.astype(np.float32), rtol=1e-6, atol=1e-6)

    # 7x7 khối, mỗi khối 2x2 ô x 9 hướng = 36 phần tử; L2-Hys cho chuẩn ~1.
    blocks = vector.reshape(7, 7, 2, 2, 9).reshape(-1, 36)
    assert blocks.shape == (49, 36)
    norms = np.linalg.norm(blocks, axis=1)
    assert np.all(norms > 0)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_hog_detects_edges_and_is_not_masked():
    image = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    image[:, :64] = 255  # cạnh dọc giữa ảnh
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)  # mask rỗng không ảnh hưởng HOG

    vector = extract_hog_features(image)

    assert np.any(vector != 0)
    assert np.isfinite(vector).all()


# ---------------------------------------------------------------------------
# LBP: lưới 2 x 2 vùng x 10 mức = 40
# ---------------------------------------------------------------------------


def test_lbp_constant_interior_gives_level_8_in_every_region():
    image = _solid_bgr((128, 128, 128))
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[10:118, 10:118] = 255  # bỏ viền 1 px để tránh biên của phép toán LBP

    vector = extract_lbp_features(image, mask)

    assert vector.shape == (40,)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()
    regions = vector.reshape(4, 10)
    for region in regions:
        np.testing.assert_allclose(region[8], 1.0, atol=1e-6)
        np.testing.assert_allclose(region.sum(), 1.0, atol=1e-6)
        assert region[9] == 0.0


@pytest.mark.parametrize(
    "region_index, rows, cols",
    [
        (0, slice(16, 48), slice(16, 48)),  # trên - trái
        (1, slice(16, 48), slice(80, 112)),  # trên - phải
        (2, slice(80, 112), slice(16, 48)),  # dưới - trái
        (3, slice(80, 112), slice(80, 112)),  # dưới - phải
    ],
)
def test_lbp_region_order_and_empty_region_gets_ten_zeros(region_index, rows, cols):
    image = _solid_bgr((128, 128, 128))
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[rows, cols] = 255

    regions = extract_lbp_features(image, mask).reshape(4, 10)

    for idx, region in enumerate(regions):
        if idx == region_index:
            np.testing.assert_allclose(region[8], 1.0, atol=1e-6)
            np.testing.assert_allclose(region.sum(), 1.0, atol=1e-6)
        else:
            assert np.all(region == 0)


def test_lbp_matches_reference_histogram_on_random_image():
    rng = np.random.default_rng(123)
    gray = rng.integers(0, 256, size=(SIZE, SIZE), dtype=np.uint8)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[10:118, 10:118] = 255
    mask[20:40, 20:40] = 0  # lỗ hổng trong vùng hợp lệ
    mask[0:5, 100:110] = 255  # vài điểm sát viền ảnh

    vector = extract_lbp_features(image, mask)
    assert vector.shape == (40,)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()

    codes = local_binary_pattern(gray, P=8, R=1, method="uniform")
    codes = np.rint(codes).astype(np.intp)
    # Ảnh ngẫu nhiên tạo đủ cả mức 9 (pattern không uniform) trong nội vùng.
    assert (codes[10:118, 10:118] == 9).any()

    expected = []
    for row in range(2):
        for col in range(2):
            r0, r1 = row * 64, (row + 1) * 64
            c0, c1 = col * 64, (col + 1) * 64
            valid = mask[r0:r1, c0:c1] > 0
            counts = np.bincount(codes[r0:r1, c0:c1][valid], minlength=10).astype(np.float64)
            expected.append(counts / counts.sum())
    expected = np.concatenate(expected).astype(np.float32)
    np.testing.assert_allclose(vector, expected, rtol=0, atol=1e-6)


def test_lbp_mask_selects_between_flat_and_textured_halves():
    gray = np.full((SIZE, SIZE), 128, dtype=np.uint8)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    gray[64:, :] = (((yy[64:, :] + xx[64:, :]) % 2) * 255).astype(np.uint8)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    top_mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    top_mask[8:56, 8:120] = 255  # chỉ nửa trên (đồng màu)
    top_regions = extract_lbp_features(image, top_mask).reshape(4, 10)
    np.testing.assert_allclose(top_regions[:2, 8], 1.0, atol=1e-6)
    assert np.all(top_regions[:, 9] == 0.0)
    assert np.all(top_regions[2:] == 0.0)  # nửa dưới không có điểm hợp lệ

    bottom_mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    bottom_mask[72:120, 8:120] = 255  # chỉ nửa dưới (bàn cờ)
    bottom_regions = extract_lbp_features(image, bottom_mask).reshape(4, 10)
    assert np.all(bottom_regions[:2] == 0.0)  # nửa trên không có điểm hợp lệ
    # Vùng bàn cờ sinh cả mức 0 (tâm trắng) lẫn mức 8 (tâm đen), khác nửa trên.
    assert np.all(bottom_regions[2:, 0] > 0.0)
    assert np.all(bottom_regions[2:, 8] > 0.0)


# ---------------------------------------------------------------------------
# Mặt nạ rỗng và kiểm tra đầu vào
# ---------------------------------------------------------------------------


def test_extract_features_with_empty_mask(random_bgr_mask):
    image, _ = random_bgr_mask
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)

    vector = extract_features(image, mask)

    assert vector.shape == (2316,)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()
    assert np.all(vector[FEATURE_SLICES["hsv"]] == 0)
    assert np.all(vector[FEATURE_SLICES["lbp"]] == 0)
    # HOG không phụ thuộc mặt nạ nên vẫn có giá trị từ ảnh.
    assert np.any(vector[FEATURE_SLICES["hog"]] != 0)


@pytest.mark.parametrize(
    "bad_image",
    [
        np.zeros((SIZE, SIZE), dtype=np.uint8),  # ảnh xám 2D
        np.zeros((SIZE, SIZE, 4), dtype=np.uint8),  # 4 kênh
        np.zeros((SIZE // 2, SIZE, 3), dtype=np.uint8),  # sai kích thước
        np.zeros((SIZE, SIZE, 3), dtype=np.float32),  # sai dtype
        "không phải ảnh",
        None,
    ],
)
def test_invalid_image_raises_value_error(bad_image):
    valid_image = _solid_bgr((10, 20, 30))
    mask = _full_mask()

    with pytest.raises(ValueError):
        extract_features(bad_image, mask)
    with pytest.raises(ValueError):
        extract_hog_features(bad_image)
    with pytest.raises(ValueError):
        extract_hsv_features(bad_image, mask)
    with pytest.raises(ValueError):
        extract_lbp_features(bad_image, mask)
    # Ảnh hợp lệ vẫn dùng được bình thường.
    assert extract_features(valid_image, mask).shape == (2316,)


@pytest.mark.parametrize(
    "bad_mask",
    [
        np.zeros((SIZE, SIZE - 1), dtype=np.uint8),  # sai shape
        np.zeros((SIZE, SIZE, 1), dtype=np.uint8),  # sai số chiều
        np.zeros((SIZE, SIZE), dtype=np.float32),  # sai dtype
        np.zeros((SIZE, SIZE), dtype=np.bool_),  # bool thay vì uint8
        np.full((SIZE, SIZE), 1, dtype=np.uint8),  # giá trị không phải 0/255
        None,
    ],
)
def test_invalid_mask_raises_value_error(bad_mask):
    image = _solid_bgr((10, 20, 30))

    with pytest.raises(ValueError):
        extract_features(image, bad_mask)
    with pytest.raises(ValueError):
        extract_hsv_features(image, bad_mask)
    with pytest.raises(ValueError):
        extract_lbp_features(image, bad_mask)
