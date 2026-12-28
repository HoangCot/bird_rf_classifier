"""Kiểm thử đầu-cuối (End-to-End) cho luồng dự đoán ``src/predict.py`` và thành phần Web.

Phụ trách: Huy (Thành viên 5).
Chạy bằng::

    pytest tests/test_pipeline.py -v
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest
from sklearn.preprocessing import StandardScaler

from app.components.charts import plot_model_comparison, plot_top_k_predictions
from app.components.image_cropper import draw_bbox_overlay
from src.features import FEATURE_DIM
from src.predict import (
    BirdPredictor,
    DEFAULT_BIRD_INFO_PATH,
    DEFAULT_MODELS_DIR,
    PredictionResult,
    clamp_bbox,
    parse_attribute_scores,
    predict_image,
)
from src.preprocessing import (
    STATUS_FALLBACK_FULL_FRAME,
    TARGET_SIZE,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_TEST_DIR = PROJECT_ROOT / "data" / "processed" / "test"
FEATURES_DIR = PROJECT_ROOT / "data" / "features"


def _make_bird_like_bgr(width: int = 240, height: int = 180, seed: int = 7) -> np.ndarray:
    """Tạo ảnh màu BGR giả lập có nền xanh lá và vật thể chim ở giữa để test GrabCut."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Nền thiên nhiên có nhiễu nhẹ
    img[:, :, 0] = rng.integers(30, 60, size=(height, width), dtype=np.uint8)
    img[:, :, 1] = rng.integers(110, 155, size=(height, width), dtype=np.uint8)
    img[:, :, 2] = rng.integers(35, 65, size=(height, width), dtype=np.uint8)
    # Vật thể màu nổi ở giữa (thân + đầu chim giả lập)
    cv2.ellipse(img, (width // 2, height // 2 + 10), (48, 30), 0, 0, 360, (35, 70, 210), -1)
    cv2.circle(img, (width // 2 + 36, height // 2 - 14), 18, (25, 190, 235), -1)
    cv2.circle(img, (width // 2 + 42, height // 2 - 18), 4, (15, 15, 15), -1)
    return img


@pytest.fixture()
def synthetic_model_bundle(tmp_path: Path) -> dict[str, Path]:
    """Tạo bộ artifact giả lập nhỏ gọn (2316 -> 64 chiều, 6 loài) để kiểm thử độc lập."""
    rng = np.random.default_rng(42)
    n_classes = 6
    n_per_class = 8
    n_samples = n_classes * n_per_class

    X = rng.normal(0.0, 1.0, size=(n_samples, FEATURE_DIM)).astype(np.float32)
    y = np.repeat(np.arange(n_classes, dtype=np.int64), n_per_class)
    for c in range(n_classes):
        X[y == c, c * 10 : (c + 1) * 10] += 3.5

    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X).astype(np.float32)

    selector = SelectKBest(k=64).fit(X_scaled, y)
    X_sel = selector.transform(X_scaled).astype(np.float32)

    rf = RandomForestClassifier(
        n_estimators=25,
        random_state=42,
        n_jobs=1,
    ).fit(X_sel, y)

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, models_dir / "scaler.joblib")
    joblib.dump(selector, models_dir / "selector_pca.joblib")
    joblib.dump(rf, models_dir / "rf_model.joblib")

    label_map = {str(i): f"Synthetic Bird {i}" for i in range(n_classes)}
    label_map_path = models_dir / "label_map.json"
    label_map_path.write_text(json.dumps(label_map, indent=2), encoding="utf-8")

    bird_info_path = tmp_path / "bird_info.csv"
    pd.DataFrame(
        [
            {
                "class_id": i,
                "orig_class_id": i + 1,
                "raw_class_name": f"{i + 1:03d}.Synthetic_Bird_{i}",
                "display_name": f"Synthetic Bird {i}",
                "scientific_name": f"Avis syntheticus {i}",
                "num_images": 50 + i,
                "top_attributes": "eye color: black; bill shape: cone",
                "top_attributes_scores": "eye color: black (95.0%); bill shape: cone (82.5%)",
            }
            for i in range(n_classes)
        ]
    ).to_csv(bird_info_path, index=False)

    return {
        "models_dir": models_dir,
        "label_map_path": label_map_path,
        "bird_info_path": bird_info_path,
    }


def _assert_valid_prediction_result(
    result: PredictionResult,
    *,
    expected_top_k: int,
    n_classes: int,
    expected_raw_dim: int = FEATURE_DIM,
) -> None:
    assert isinstance(result, PredictionResult)
    assert result.top_k == expected_top_k
    assert len(result.predictions) == expected_top_k
    assert result.raw_feature_dim == expected_raw_dim
    assert result.selected_feature_dim > 0
    assert result.processed_image_bgr.shape == (TARGET_SIZE, TARGET_SIZE, 3)
    assert result.processed_image_bgr.dtype == np.uint8
    assert result.processed_mask.shape == (TARGET_SIZE, TARGET_SIZE)
    assert result.processed_mask.dtype == np.uint8
    assert set(np.unique(result.processed_mask)).issubset({0, 255})
    assert 0.0 <= result.foreground_fraction <= 1.0
    assert result.probabilities.shape == (n_classes,)
    assert np.isfinite(result.probabilities).all()
    assert abs(float(result.probabilities.sum()) - 1.0) < 1e-4

    seen_ids: set[int] = set()
    prev_prob = 1.01
    for expected_rank, item in enumerate(result.predictions, start=1):
        assert item.rank == expected_rank
        assert 0 <= item.class_id < n_classes
        assert item.class_id not in seen_ids
        seen_ids.add(item.class_id)
        assert isinstance(item.species_name, str) and len(item.species_name) > 0
        assert 0.0 <= item.probability <= 1.0
        assert item.probability <= prev_prob + 1e-12
        prev_prob = item.probability

    assert sum(p.probability for p in result.predictions) <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# 1. Kiểm thử các hàm tiện ích & biên đầu vào
# ---------------------------------------------------------------------------


def test_clamp_bbox_and_parse_attribute_scores() -> None:
    assert clamp_bbox(None, width=400, height=300) == (0, 0, 400, 300)
    assert clamp_bbox((-10, -5, 500, 400), width=400, height=300) == (0, 0, 400, 300)
    assert clamp_bbox((50, 40, 120, 90), width=400, height=300) == (50, 40, 120, 90)

    with pytest.raises(ValueError):
        clamp_bbox((10, 10, 0, 50), width=400, height=300)
    with pytest.raises(ValueError):
        clamp_bbox((10, 10, np.nan, 50), width=400, height=300)

    parsed = parse_attribute_scores("eye color: black (99.2%); crown color: red (88.8%)")
    assert parsed == [("eye color: black", 99.2), ("crown color: red", 88.8)]
    assert parse_attribute_scores(None) == []


# ---------------------------------------------------------------------------
# 2. Kiểm thử đầu-cuối trên artifact giả lập (nhanh, độc lập, đủ mọi loại ảnh)
# ---------------------------------------------------------------------------


def test_end_to_end_pipeline_multiple_image_formats(
    synthetic_model_bundle: dict[str, Path],
    tmp_path: Path,
) -> None:
    predictor = BirdPredictor(
        models_dir=synthetic_model_bundle["models_dir"],
        label_map_path=synthetic_model_bundle["label_map_path"],
        bird_info_path=synthetic_model_bundle["bird_info_path"],
    )

    bgr = _make_bird_like_bgr()
    jpg_path = tmp_path / "sample_bird.jpg"
    assert cv2.imwrite(str(jpg_path), bgr)

    # (a) Đường dẫn JPEG + bbox tường minh (chạy GrabCut)
    res_bbox = predictor.predict(jpg_path, bbox=(55, 40, 130, 105), top_k=3)
    _assert_valid_prediction_result(res_bbox, expected_top_k=3, n_classes=6)
    assert res_bbox.bbox == (55, 40, 130, 105)
    assert res_bbox.top1.scientific_name.startswith("Avis syntheticus")
    assert len(res_bbox.top1.top_attributes_scores) == 2

    # (b) Tính tái lập: chạy lại đúng ảnh + bbox cho kết quả y hệt
    res_repeat = predictor.predict(jpg_path, bbox=(55, 40, 130, 105), top_k=3)
    np.testing.assert_allclose(res_bbox.probabilities, res_repeat.probabilities, atol=1e-7)
    assert [p.class_id for p in res_bbox.predictions] == [p.class_id for p in res_repeat.predictions]

    # (c) Không truyền bbox -> fallback_full_frame hợp lệ
    res_full = predictor.predict(jpg_path, bbox=None, top_k=3)
    _assert_valid_prediction_result(res_full, expected_top_k=3, n_classes=6)
    assert res_full.preprocess_status == STATUS_FALLBACK_FULL_FRAME

    # (d) Ảnh xám 1 kênh dạng bytes (kiểm chứng tương thích ảnh grayscale)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ok_gray, gray_buf = cv2.imencode(".png", gray)
    assert ok_gray
    res_gray = predictor.predict(gray_buf.tobytes(), bbox=(50, 40, 130, 100), top_k=3)
    _assert_valid_prediction_result(res_gray, expected_top_k=3, n_classes=6)

    # (e) Ảnh RGBA 4 kênh dạng file-like (giống st.file_uploader)
    pil_rgba = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    rgba_stream = io.BytesIO()
    pil_rgba.save(rgba_stream, format="PNG")
    res_rgba = predictor.predict(rgba_stream, bbox=(50, 40, 130, 100), top_k=3)
    _assert_valid_prediction_result(res_rgba, expected_top_k=3, n_classes=6)

    # (f) Đầu vào là PIL.Image trực tiếp qua hàm tiện ích predict_image()
    res_pil = predict_image(pil_rgba.convert("RGB"), bbox=(50, 40, 130, 100), top_k=3, predictor=predictor)
    _assert_valid_prediction_result(res_pil, expected_top_k=3, n_classes=6)
    assert "predictions" in res_pil.to_dict()


def test_predict_rejects_corrupt_or_invalid_inputs(
    synthetic_model_bundle: dict[str, Path],
) -> None:
    predictor = BirdPredictor(
        models_dir=synthetic_model_bundle["models_dir"],
        label_map_path=synthetic_model_bundle["label_map_path"],
        bird_info_path=synthetic_model_bundle["bird_info_path"],
    )

    with pytest.raises(ValueError):
        predictor.predict(b"")
    with pytest.raises(ValueError):
        predictor.predict(b"not-a-valid-image-stream")
    with pytest.raises(ValueError):
        predictor.predict(_make_bird_like_bgr(), top_k=0)


# ---------------------------------------------------------------------------
# 3. Kiểm thử đầu-cuối trên mô hình THẬT (200 loài CUB-200-2011)
# ---------------------------------------------------------------------------

_REAL_ARTIFACTS_READY = (
    (DEFAULT_MODELS_DIR / "rf_model.joblib").is_file()
    and (DEFAULT_MODELS_DIR / "scaler.joblib").is_file()
    and (DEFAULT_MODELS_DIR / "selector_pca.joblib").is_file()
    and (DEFAULT_MODELS_DIR / "label_map.json").is_file()
)


@pytest.mark.skipif(not _REAL_ARTIFACTS_READY, reason="Chưa có đủ artifact mô hình thật trong models/")
def test_end_to_end_real_200_class_model_any_image() -> None:
    """Đầu vào 1 ảnh bất kỳ -> chạy đủ pipeline Huân + Sáng -> Top-3 loài hợp lệ (0..199)."""
    predictor = BirdPredictor(
        models_dir=DEFAULT_MODELS_DIR,
        bird_info_path=DEFAULT_BIRD_INFO_PATH,
    )

    arbitrary_img = _make_bird_like_bgr(width=320, height=240, seed=123)
    result = predictor.predict(arbitrary_img, bbox=(80, 50, 160, 140), top_k=3)

    _assert_valid_prediction_result(result, expected_top_k=3, n_classes=200)
    assert result.selected_feature_dim == 1100
    for item in result.predictions:
        assert item.species_name == predictor.artifacts.label_map[item.class_id]
        assert item.num_images is not None and item.num_images >= 41

    # Kiểm chứng thêm độ khớp 100% giữa predict_from_preprocessed và X_test.npy nếu có data/features
    index_csv = FEATURES_DIR / "index.csv"
    x_test_npy = FEATURES_DIR / "X_test.npy"
    if index_csv.is_file() and x_test_npy.is_file() and PROCESSED_TEST_DIR.is_dir():
        idx_df = pd.read_csv(index_csv)
        test_rows = idx_df[idx_df["split"] == "test"]
        first_row = test_rows.iloc[0]
        image_id = int(first_row["image_id"])
        row_index = int(first_row["row_index"])

        png_path = PROCESSED_TEST_DIR / f"{image_id}.png"
        mask_path = PROCESSED_TEST_DIR / "masks" / f"{image_id}.png"
        if png_path.is_file() and mask_path.is_file():
            img_128 = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
            mask_128 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            res_pre = predictor.predict_from_preprocessed(img_128, mask_128, top_k=3)
            _assert_valid_prediction_result(res_pre, expected_top_k=3, n_classes=200)

            X_test = np.load(x_test_npy)
            items_direct, probs_direct, _, _ = predictor.predict_from_features(
                X_test[row_index], top_k=3
            )
            np.testing.assert_allclose(res_pre.probabilities, probs_direct, atol=1e-6)
            assert [p.class_id for p in res_pre.predictions] == [p.class_id for p in items_direct]


# ---------------------------------------------------------------------------
# 4. Kiểm thử các hàm trợ giúp giao diện (charts & image_cropper)
# ---------------------------------------------------------------------------


def test_ui_helpers_overlay_and_charts(synthetic_model_bundle: dict[str, Path]) -> None:
    predictor = BirdPredictor(
        models_dir=synthetic_model_bundle["models_dir"],
        label_map_path=synthetic_model_bundle["label_map_path"],
        bird_info_path=synthetic_model_bundle["bird_info_path"],
    )
    bgr = _make_bird_like_bgr()
    res = predictor.predict(bgr, bbox=(40, 30, 140, 110), top_k=3)

    # Biểu đồ Top-3 Plotly hợp lệ
    fig_top3 = plot_top_k_predictions(res.predictions)
    assert len(fig_top3.data) == 1
    assert len(fig_top3.data[0].x) == 3

    # Biểu đồ đối chứng mô hình với dữ liệu JSON mẫu
    fig_cmp = plot_model_comparison(
        [
            {"name": "Decision Tree", "top1_acc": 0.08, "top3_acc": 0.14, "macro_f1": 0.07},
            {"name": "Random Forest", "top1_acc": 0.274, "top3_acc": 0.439, "macro_f1": 0.254},
        ]
    )
    assert fig_cmp is not None
    assert len(fig_cmp.data) == 3

    # Overlay bbox + vùng nới GrabCut không làm đổi kích thước ảnh
    pil_rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    overlay = draw_bbox_overlay(pil_rgb, (40, 30, 140, 110), show_grabcut_margin=True)
    assert overlay.size == pil_rgb.size
    assert overlay.mode == "RGB"


# ---------------------------------------------------------------------------
# 5. Kiểm thử hiệu chuẩn xác suất (OOB Temperature Scaling & ECE) — Task 1 TDD
# ---------------------------------------------------------------------------


def test_temperature_scaling_preserves_ranking_and_handles_zeros() -> None:
    from src.predict import apply_temperature_scaling

    raw = np.array([0.0, 0.0677, 0.0559, 0.0225, 0.0, 0.8539], dtype=np.float64)
    cal = apply_temperature_scaling(raw, temperature=0.5)

    assert cal.shape == raw.shape
    assert np.isfinite(cal).all()
    assert abs(float(cal.sum()) - 1.0) < 1e-6
    # Thứ hạng các phần tử dương phải giữ nguyên 100%
    pos = raw > 0
    assert list(np.argsort(-raw[pos])) == list(np.argsort(-cal[pos]))
    # Với T < 1.0, lớp dẫn đầu sắc nét hơn
    assert cal.max() > raw.max()
    # Với T = 1.0, phân bố không đổi
    np.testing.assert_allclose(apply_temperature_scaling(raw, temperature=1.0), raw, atol=1e-7)

    with pytest.raises(ValueError):
        apply_temperature_scaling(raw, temperature=0.0)


def test_calibration_fallback_when_file_missing(synthetic_model_bundle: dict[str, Path]) -> None:
    predictor = BirdPredictor(
        models_dir=synthetic_model_bundle["models_dir"],
        label_map_path=synthetic_model_bundle["label_map_path"],
        bird_info_path=synthetic_model_bundle["bird_info_path"],
    )
    res = predictor.predict(_make_bird_like_bgr(), bbox=(50, 40, 130, 100), top_k=3)

    assert res.temperature == pytest.approx(1.0)
    np.testing.assert_allclose(res.calibrated_probabilities, res.probabilities, atol=1e-7)
    for item in res.predictions:
        assert item.calibrated_probability == pytest.approx(item.probability, abs=1e-7)


def test_prediction_item_calibration_fields_and_top_k_share(
    synthetic_model_bundle: dict[str, Path],
) -> None:
    cal_path = synthetic_model_bundle["models_dir"] / "calibration.json"
    cal_path.write_text(json.dumps({"temperature": 0.45}), encoding="utf-8")

    predictor = BirdPredictor(
        models_dir=synthetic_model_bundle["models_dir"],
        label_map_path=synthetic_model_bundle["label_map_path"],
        bird_info_path=synthetic_model_bundle["bird_info_path"],
    )
    res = predictor.predict(_make_bird_like_bgr(), bbox=(50, 40, 130, 100), top_k=3)

    assert res.temperature == pytest.approx(0.45)
    assert isinstance(res.confidence_label, str) and len(res.confidence_label) > 0
    assert abs(float(res.calibrated_probabilities.sum()) - 1.0) < 1e-6
    assert sum(p.top_k_share for p in res.predictions) == pytest.approx(1.0, abs=1e-5)

    for item in res.predictions:
        assert 0.0 <= item.calibrated_probability <= 1.0
        assert item.lift_vs_random == pytest.approx(item.probability * 6.0, rel=1e-4)

    payload = res.to_dict()
    assert payload["temperature"] == pytest.approx(0.45)
    assert "confidence_label" in payload
    assert "calibrated_probability" in payload["predictions"][0]
    assert "top_k_share" in payload["predictions"][0]
    assert "lift_vs_random" in payload["predictions"][0]


def test_ece_drops_after_fitting_temperature() -> None:
    from src.predict import (
        apply_temperature_scaling,
        compute_expected_calibration_error,
        fit_temperature_from_probabilities,
    )

    rng = np.random.default_rng(7)
    n_samples, n_classes = 300, 20
    classes = np.arange(n_classes, dtype=np.int64)
    y_true = rng.integers(0, n_classes, size=n_samples)
    # Giả lập phân bố bị nén (under-confident) giống RF nhiều lớp
    logits = rng.normal(0.0, 0.25, size=(n_samples, n_classes))
    for i, c in enumerate(y_true):
        logits[i, c] += 1.4
    logits -= logits.max(axis=1, keepdims=True)
    # Chia cho nhiệt độ lớn để cố tình làm xác suất bị dàn mỏng
    raw_probs = np.exp(logits / 2.5)
    raw_probs /= raw_probs.sum(axis=1, keepdims=True)

    ece_before, bins_before = compute_expected_calibration_error(raw_probs, y_true, classes)
    t_opt = fit_temperature_from_probabilities(raw_probs, y_true, classes)
    cal_probs = apply_temperature_scaling(raw_probs, t_opt)
    ece_after, bins_after = compute_expected_calibration_error(cal_probs, y_true, classes)

    assert 0.05 < t_opt < 0.9
    assert ece_after < ece_before
    assert not bins_before.empty and not bins_after.empty


def test_fit_temperature_handles_sparse_zero_vote_oob_probabilities() -> None:
    """Mô phỏng xác suất OOB thưa (nhiều lớp đúng có 0 phiếu) — Brier Score không được đẩy T > 1."""
    from src.predict import (
        apply_temperature_scaling,
        compute_expected_calibration_error,
        fit_temperature_from_probabilities,
    )

    rng = np.random.default_rng(19)
    n_samples, n_classes = 400, 50
    classes = np.arange(n_classes, dtype=np.int64)
    y_true = rng.integers(0, n_classes, size=n_samples)

    # Tạo ma trận xác suất thưa (40% lớp = 0, trong đó ~15% mẫu có p_true = 0) nhưng bị nén mạnh
    probs = rng.uniform(0.005, 0.025, size=(n_samples, n_classes))
    zero_mask = rng.random(size=(n_samples, n_classes)) < 0.35
    probs[zero_mask] = 0.0
    for i, c in enumerate(y_true):
        if i % 6 != 0:  # 83% mẫu lớp đúng có phiếu cao hơn nhưng vẫn bị dàn mỏng
            probs[i, c] = 0.14
        else:
            probs[i, c] = 0.0  # 17% mẫu OOB có p_true = 0.0
    probs /= probs.sum(axis=1, keepdims=True)

    ece_raw, _ = compute_expected_calibration_error(probs, y_true, classes)
    t_opt = fit_temperature_from_probabilities(probs, y_true, classes)
    cal = apply_temperature_scaling(probs, t_opt)
    ece_cal, _ = compute_expected_calibration_error(cal, y_true, classes)

    assert t_opt < 0.9, f"T phải < 0.9 cho phân bố under-confident thưa, nhận được {t_opt}"
    assert ece_cal < ece_raw


# ---------------------------------------------------------------------------
# 6. Kiểm thử biểu đồ hiệu chuẩn & chế độ Top-K — Task 2 TDD
# ---------------------------------------------------------------------------


def test_charts_support_calibrated_mode_and_reliability_diagram(
    synthetic_model_bundle: dict[str, Path],
) -> None:
    from app.components.charts import plot_reliability_diagram

    cal_path = synthetic_model_bundle["models_dir"] / "calibration.json"
    cal_path.write_text(json.dumps({"temperature": 0.45}), encoding="utf-8")
    predictor = BirdPredictor(
        models_dir=synthetic_model_bundle["models_dir"],
        label_map_path=synthetic_model_bundle["label_map_path"],
        bird_info_path=synthetic_model_bundle["bird_info_path"],
    )
    res = predictor.predict(_make_bird_like_bgr(), bbox=(40, 30, 140, 110), top_k=3)

    fig_cal = plot_top_k_predictions(res.predictions, mode="calibrated")
    fig_raw = plot_top_k_predictions(res.predictions, mode="raw")
    assert len(fig_cal.data) == 1 and len(fig_raw.data) == 1
    assert fig_cal.data[0].x[-1] != fig_raw.data[0].x[-1]

    bins_df = pd.DataFrame(
        [
            {"bin_center": 0.1, "mean_conf": 0.08, "empirical_acc": 0.30, "count": 50},
            {"bin_center": 0.3, "mean_conf": 0.25, "empirical_acc": 0.55, "count": 30},
        ]
    )
    fig_rel = plot_reliability_diagram(
        bins_df, bins_df, ece_raw=0.208, ece_cal=0.0367, temperature=0.4515
    )
    assert len(fig_rel.data) >= 3


# ---------------------------------------------------------------------------
# 7. Kiểm thử hồi quy sau Code Review (Top-K reslice & Legend margin)
# ---------------------------------------------------------------------------


def test_predictor_with_top_k_reslices_cached_result(
    synthetic_model_bundle: dict[str, Path],
) -> None:
    cal_path = synthetic_model_bundle["models_dir"] / "calibration.json"
    cal_path.write_text(json.dumps({"temperature": 0.45}), encoding="utf-8")
    predictor = BirdPredictor(
        models_dir=synthetic_model_bundle["models_dir"],
        label_map_path=synthetic_model_bundle["label_map_path"],
        bird_info_path=synthetic_model_bundle["bird_info_path"],
    )
    res3 = predictor.predict(_make_bird_like_bgr(), bbox=(40, 30, 140, 110), top_k=3)
    res5 = predictor.with_top_k(res3, top_k=5)

    assert res5.top_k == 5
    assert len(res5.predictions) == 5
    assert [p.class_id for p in res5.predictions[:3]] == [p.class_id for p in res3.predictions]
    assert sum(p.top_k_share for p in res5.predictions) == pytest.approx(1.0, abs=1e-5)


def test_multi_trace_charts_reserve_top_margin_for_legend() -> None:
    from app.components.charts import plot_reliability_diagram

    bins_df = pd.DataFrame(
        [
            {"bin_center": 0.1, "mean_conf": 0.08, "empirical_acc": 0.30, "count": 50},
            {"bin_center": 0.3, "mean_conf": 0.25, "empirical_acc": 0.55, "count": 30},
        ]
    )
    fig_rel = plot_reliability_diagram(
        bins_df, bins_df, ece_raw=0.208, ece_cal=0.0367, temperature=0.4515
    )
    assert (fig_rel.layout.margin.t or 0) >= 75


def test_charts_parse_vietnamese_dang_model_metrics_schema() -> None:
    """Đảm bảo charts.py đọc trực tiếp schema tiếng Việt từ models/model_metrics.json của Đăng."""
    from app.components.charts import plot_ablation_study, plot_model_comparison

    metrics_path = DEFAULT_MODELS_DIR / "model_metrics.json"
    if metrics_path.is_file():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        models_raw = payload["models"]
        ablation_raw = payload["ablation"]
    else:
        models_raw = [
            {
                "mo_hinh": "RandomForest",
                "dac_trung": "IG 1100",
                "test_top1": 0.274,
                "test_top3": 0.444,
                "test_macro_f1": 0.252,
            },
            {
                "mo_hinh": "DecisionTree",
                "dac_trung": "IG 1100",
                "test_top1": 0.069,
                "test_top3": 0.110,
                "test_macro_f1": 0.067,
            },
        ]
        ablation_raw = [
            {"nhom": "HSV", "so_chieu": 512, "test_top1": 0.219, "test_top3": 0.376, "test_macro_f1": 0.200},
            {"nhom": "HOG", "so_chieu": 1764, "test_top1": 0.118, "test_top3": 0.214, "test_macro_f1": 0.101},
        ]

    fig_cmp = plot_model_comparison(models_raw)
    assert fig_cmp is not None
    assert len(fig_cmp.data) == 3
    assert len(fig_cmp.data[0].x) == len(models_raw)
    assert len(set(fig_cmp.data[0].x)) == len(models_raw)
    assert any("IG 1100" in str(lbl) for lbl in fig_cmp.data[0].x)

    fig_abl = plot_ablation_study(ablation_raw)
    assert fig_abl is not None
    assert len(fig_abl.data) == 3
    assert len(fig_abl.data[0].x) == len(ablation_raw)
    assert any("HSV" in str(lbl) for lbl in fig_abl.data[0].x)





