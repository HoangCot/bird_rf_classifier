"""Luồng dự đoán (Inference Pipeline) cho hệ thống nhận diện 200 loài chim.

Module phụ trách bởi Huy (Thành viên 5):
- Nạp các artifact đã huấn luyện: ``models/scaler.joblib``,
  ``models/selector_pca.joblib``, ``models/rf_model.joblib``,
  ``models/label_map.json``, bảng thông tin loài ``data/metadata/bird_info.csv``
  và (tùy chọn) tham số hiệu chuẩn xác suất ``models/calibration.json``.
- Chạy đúng quy trình tiền xử lý ảnh (``src/preprocessing.py``) và trích xuất
  đặc trưng 2,316 chiều HSV + HOG + LBP (``src/features.py``) của Huân để bảo
  đảm không phát sinh sai lệch giữa huấn luyện và suy luận (train-serve skew).
- Biến đổi đặc trưng qua ``StandardScaler`` và ``SelectKBest`` Information Gain
  (``src/feature_selection.py``), sau đó suy luận xác suất với Random Forest và
  áp dụng hiệu chuẩn hậu nghiệm (OOB Temperature Scaling, bảo toàn 100% thứ hạng
  Top-K) để trả về **Top-K loài (mặc định Top-3)** kèm xác suất và thông tin loài.

Có thể dùng như thư viện Python (cho Web Streamlit, ``tests/test_pipeline.py``)
hoặc chạy trực tiếp qua CLI::

    python -m src.predict --image path/to/bird.jpg --top-k 3
    python -m src.predict --fit-calibration
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

# Cho phép chạy trực tiếp bằng `python src/predict.py` hoặc `python -m src.predict`.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.ensemble._forest import _generate_unsampled_indices, _get_n_samples_bootstrap
from sklearn.metrics import log_loss

from src.feature_selection import (
    EXPECTED_FEATURE_DIM,
    FEATURES_DIR,
    MODELS_DIR,
    load_feature_arrays,
    load_feature_artifacts,
    transform_features,
)
from src.features import FEATURE_DIM, extract_features
from src.preprocessing import (
    PreprocessResult,
    TARGET_SIZE,
    load_image_bgr,
    preprocess_image,
)
from src.train import load_rf_model

# Tích hợp mềm với src/config.py (nếu đã có trong repo).
try:
    from src import config as _cfg  # type: ignore[attr-defined]
except ImportError:
    _cfg = None

PROJECT_ROOT: Path = Path(getattr(_cfg, "PROJECT_ROOT", _PROJECT_ROOT))
DEFAULT_MODELS_DIR: Path = Path(getattr(_cfg, "MODELS_DIR", MODELS_DIR))
DEFAULT_FEATURES_DIR: Path = Path(getattr(_cfg, "FEATURES_DIR", FEATURES_DIR))
DEFAULT_METADATA_DIR: Path = Path(
    getattr(_cfg, "METADATA_DIR", PROJECT_ROOT / "data" / "metadata")
)
DEFAULT_LABEL_MAP_PATH: Path = Path(
    getattr(_cfg, "LABEL_MAP_PATH", DEFAULT_MODELS_DIR / "label_map.json")
)
DEFAULT_BIRD_INFO_PATH: Path = Path(
    getattr(_cfg, "BIRD_INFO_PATH", DEFAULT_METADATA_DIR / "bird_info.csv")
)
DEFAULT_CALIBRATION_PATH: Path = Path(
    getattr(_cfg, "CALIBRATION_PATH", DEFAULT_MODELS_DIR / "calibration.json")
)

STATUS_PRECOMPUTED = "precomputed"

_ATTR_SCORE_RE = re.compile(r"^(.*?)\s*\(([0-9]+(?:\.[0-9]+)?)%\)\s*$")

__all__ = [
    "ModelArtifacts",
    "PredictionItem",
    "PredictionResult",
    "BirdPredictor",
    "STATUS_PRECOMPUTED",
    "DEFAULT_MODELS_DIR",
    "DEFAULT_FEATURES_DIR",
    "DEFAULT_METADATA_DIR",
    "DEFAULT_LABEL_MAP_PATH",
    "DEFAULT_BIRD_INFO_PATH",
    "DEFAULT_CALIBRATION_PATH",
    "clamp_bbox",
    "parse_attribute_scores",
    "apply_temperature_scaling",
    "compute_expected_calibration_error",
    "fit_temperature_from_probabilities",
    "fit_and_save_oob_calibration",
    "load_calibration_temperature",
    "classify_confidence_level",
    "load_label_map",
    "load_bird_info",
    "load_artifacts",
    "coerce_image_to_bgr",
    "predict_image",
]


@dataclass(frozen=True)
class PredictionItem:
    """Một ứng viên loài chim trong danh sách Top-K dự đoán."""

    rank: int
    class_id: int
    species_name: str
    probability: float  # Xác suất bỏ phiếu mềm thô của 500 cây RF
    calibrated_probability: float = 0.0  # Xác suất sau hiệu chuẩn Temperature Scaling
    top_k_share: float = 0.0  # Tỷ trọng tương đối trong nhóm Top-K ứng viên
    lift_vs_random: float = 0.0  # Hệ số vượt mức đoán ngẫu nhiên (1 / N_classes)
    raw_class_name: str = ""
    scientific_name: str = ""
    num_images: int | None = None
    top_attributes: list[str] = field(default_factory=list)
    top_attributes_scores: list[tuple[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "class_id": self.class_id,
            "species_name": self.species_name,
            "probability": self.probability,
            "probability_pct": round(self.probability * 100.0, 2),
            "calibrated_probability": self.calibrated_probability,
            "calibrated_probability_pct": round(self.calibrated_probability * 100.0, 2),
            "top_k_share": self.top_k_share,
            "top_k_share_pct": round(self.top_k_share * 100.0, 2),
            "lift_vs_random": round(self.lift_vs_random, 2),
            "raw_class_name": self.raw_class_name,
            "scientific_name": self.scientific_name,
            "num_images": self.num_images,
            "top_attributes": list(self.top_attributes),
            "top_attributes_scores": [
                {"attribute": attr, "score_pct": score}
                for attr, score in self.top_attributes_scores
            ],
        }


@dataclass
class PredictionResult:
    """Kết quả đầy đủ của một lần suy luận ảnh chim."""

    predictions: list[PredictionItem]
    top_k: int
    bbox: tuple[int, int, int, int]
    input_size: tuple[int, int]  # (width, height)
    preprocess_status: str
    processed_image_bgr: np.ndarray
    processed_mask: np.ndarray
    foreground_fraction: float
    raw_feature_dim: int
    selected_feature_dim: int
    timings_ms: dict[str, float]
    probabilities: np.ndarray
    temperature: float = 1.0
    calibrated_probabilities: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )
    confidence_label: str = "Trung bình"

    @property
    def top1(self) -> PredictionItem:
        return self.predictions[0]

    @property
    def confidence_margin(self) -> float:
        """Hiệu xác suất thô giữa Hạng 1 và Hạng 2."""
        if len(self.predictions) < 2:
            return self.predictions[0].probability if self.predictions else 0.0
        return self.predictions[0].probability - self.predictions[1].probability

    @property
    def calibrated_margin(self) -> float:
        """Hiệu xác suất hiệu chuẩn giữa Hạng 1 và Hạng 2."""
        if len(self.predictions) < 2:
            return self.predictions[0].calibrated_probability if self.predictions else 0.0
        return self.predictions[0].calibrated_probability - self.predictions[1].calibrated_probability

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "input_size": {"width": self.input_size[0], "height": self.input_size[1]},
            "bbox": {
                "x": self.bbox[0],
                "y": self.bbox[1],
                "w": self.bbox[2],
                "h": self.bbox[3],
            },
            "preprocess_status": self.preprocess_status,
            "foreground_fraction": round(self.foreground_fraction, 4),
            "raw_feature_dim": self.raw_feature_dim,
            "selected_feature_dim": self.selected_feature_dim,
            "temperature": round(float(self.temperature), 6),
            "confidence_label": self.confidence_label,
            "confidence_margin": round(self.confidence_margin, 6),
            "calibrated_margin": round(self.calibrated_margin, 6),
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "predictions": [item.to_dict() for item in self.predictions],
        }


@dataclass
class ModelArtifacts:
    """Tập hợp artifact cần thiết cho luồng suy luận thời gian thực."""

    scaler: Any
    selector: Any
    model: Any
    label_map: dict[int, str]
    bird_info: dict[int, dict[str, Any]]
    models_dir: Path
    calibration_temperature: float = 1.0
    calibration_metadata: dict[str, Any] = field(default_factory=dict)


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def parse_attribute_scores(raw_scores: str | None) -> list[tuple[str, float]]:
    """Tách chuỗi ``top_attributes_scores`` từ ``bird_info.csv`` thành cặp (thuộc tính, %)."""
    text = _clean_str(raw_scores)
    if not text:
        return []

    parsed: list[tuple[str, float]] = []
    for part in text.split(";"):
        item = part.strip()
        if not item:
            continue
        match = _ATTR_SCORE_RE.match(item)
        if match:
            label = match.group(1).strip()
            score = float(match.group(2))
            parsed.append((label, score))
        else:
            parsed.append((item, 0.0))
    return parsed


# ---------------------------------------------------------------------------
# Hiệu chuẩn xác suất hậu nghiệm cho Random Forest (OOB Temperature Scaling)
# ---------------------------------------------------------------------------


def apply_temperature_scaling(
    probabilities: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Áp dụng Temperature Scaling ``p_cal ∝ p^(1/T)`` lên vector 1D hoặc ma trận 2D.

    - Bảo toàn chính xác 100% thứ tự xếp hạng các lớp có xác suất dương.
    - Các lớp có xác suất thô bằng ``0`` giữ nguyên ``0`` (không sinh ``NaN``/``-inf``).
    - Khi ``temperature == 1.0``, phân bố xác suất giữ nguyên không đổi.
    """
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature phải là số thực dương hữu hạn, nhận được {temperature!r}")

    arr = np.asarray(probabilities, dtype=np.float64)
    if arr.ndim not in (1, 2) or arr.size == 0:
        raise ValueError(f"probabilities phải là mảng 1D hoặc 2D không rỗng, nhận shape={arr.shape}")

    squeeze = arr.ndim == 1
    mat = arr[None, :] if squeeze else arr

    if abs(temp - 1.0) < 1e-12:
        sums = mat.sum(axis=1, keepdims=True)
        out = np.where(sums > 0.0, mat / np.where(sums > 0.0, sums, 1.0), 0.0)
        return out[0] if squeeze else out

    out = np.zeros_like(mat, dtype=np.float64)
    for row_idx in range(mat.shape[0]):
        row = mat[row_idx]
        pos = row > 0.0
        if not np.any(pos):
            out[row_idx] = np.full(row.shape, 1.0 / row.shape[0], dtype=np.float64)
            continue
        log_vals = np.log(row[pos]) / temp
        log_vals -= np.max(log_vals)
        exp_vals = np.exp(log_vals)
        total = float(exp_vals.sum())
        if total > 0.0 and np.isfinite(total):
            out[row_idx, pos] = exp_vals / total
        else:
            out[row_idx] = row / float(row.sum())

    return out[0] if squeeze else out


def compute_expected_calibration_error(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    classes: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, pd.DataFrame]:
    """Tính sai số hiệu chuẩn kỳ vọng (ECE) và bảng từng khoảng cho Reliability Diagram."""
    probs = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    cls = np.asarray(classes, dtype=np.int64)

    if probs.ndim != 2 or probs.shape[0] != y.shape[0] or probs.shape[1] != cls.shape[0]:
        raise ValueError("Kích thước probabilities, y_true và classes không tương thích.")

    conf = probs.max(axis=1)
    preds = cls[np.argmax(probs, axis=1)]
    correct = (preds == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    rows: list[dict[str, Any]] = []
    ece_total = 0.0
    n_total = float(len(y))

    for i in range(int(n_bins)):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        count = int(mask.sum())
        if count > 0:
            mean_conf = float(conf[mask].mean())
            emp_acc = float(correct[mask].mean())
            ece_total += (count / n_total) * abs(emp_acc - mean_conf)
            rows.append(
                {
                    "bin_lo": lo,
                    "bin_hi": hi,
                    "bin_center": (lo + hi) / 2.0,
                    "mean_conf": mean_conf,
                    "empirical_acc": emp_acc,
                    "count": count,
                }
            )

    return float(ece_total), pd.DataFrame(rows)


def fit_temperature_from_probabilities(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    classes: np.ndarray,
    bounds: tuple[float, float] = (0.05, 2.0),
) -> float:
    """Tìm hệ số nhiệt độ ``T > 0`` tối thiểu hóa Multi-class Brier Score.

    Dùng Multi-class Brier Score (hàm chấm điểm chuẩn *strictly proper scoring rule*)
    thay vì Log-Loss chưa làm trơn để không bị phân kỳ khi xác suất OOB của
    Random Forest nhiều lớp có nhiều phần tử bằng ``0`` ở lớp đúng.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    cls = np.asarray(classes, dtype=np.int64)

    class_to_col = {int(c): idx for idx, c in enumerate(cls)}
    y_cols = np.array([class_to_col[int(lbl)] for lbl in y], dtype=np.int64)
    y_onehot = np.zeros_like(probs, dtype=np.float64)
    y_onehot[np.arange(len(y)), y_cols] = 1.0

    def _brier(temp: float) -> float:
        p_cal = apply_temperature_scaling(probs, temp)
        return float(np.mean(np.sum((p_cal - y_onehot) ** 2, axis=1)))

    opt = minimize_scalar(_brier, bounds=bounds, method="bounded")
    return float(opt.x)


def _compute_rf_oob_probabilities(
    rf_model: Any,
    X_train_selected: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính chính xác xác suất Out-Of-Bag (OOB) của 500 cây RF đã huấn luyện trên X_train."""
    if not getattr(rf_model, "bootstrap", False):
        raise ValueError("Mô hình Random Forest phải huấn luyện với bootstrap=True mới tính được OOB.")

    n_samples = int(X_train_selected.shape[0])
    n_classes = int(len(rf_model.classes_))

    # Hỗ trợ chữ ký _get_n_samples_bootstrap / _generate_unsampled_indices across sklearn 1.6-1.10
    n_boot_sig = inspect.signature(_get_n_samples_bootstrap).parameters
    if "sample_weight" in n_boot_sig:
        n_samples_bootstrap = _get_n_samples_bootstrap(
            n_samples, rf_model.max_samples, None
        )
    else:
        n_samples_bootstrap = _get_n_samples_bootstrap(n_samples, rf_model.max_samples)

    unsampled_sig = inspect.signature(_generate_unsampled_indices).parameters
    has_sw = "sample_weight" in unsampled_sig

    oob_sum = np.zeros((n_samples, n_classes), dtype=np.float64)
    oob_count = np.zeros(n_samples, dtype=np.int64)

    for tree in rf_model.estimators_:
        if has_sw:
            unsampled = _generate_unsampled_indices(
                tree.random_state, n_samples, n_samples_bootstrap, None
            )
        else:
            unsampled = _generate_unsampled_indices(
                tree.random_state, n_samples, n_samples_bootstrap
            )
        if unsampled.size == 0:
            continue
        oob_sum[unsampled] += tree.predict_proba(X_train_selected[unsampled])
        oob_count[unsampled] += 1

    valid_mask = oob_count > 0
    oob_proba = np.zeros_like(oob_sum)
    oob_proba[valid_mask] = oob_sum[valid_mask] / oob_count[valid_mask, None]
    return oob_proba, valid_mask


def fit_and_save_oob_calibration(
    features_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Ước lượng Temperature Scaling chỉ từ xác suất OOB tập Train và lưu ``models/calibration.json``."""
    base_models = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    base_features = Path(features_dir) if features_dir is not None else DEFAULT_FEATURES_DIR

    data = load_feature_arrays(features_dir=base_features, load_test=False)
    scaler, selector = load_feature_artifacts(models_dir=base_models)
    rf_model = load_rf_model(models_dir=base_models)

    X_train_sel = transform_features(data["X_train"], scaler=scaler, selector=selector)
    y_train = data["y_train"]
    classes = np.asarray(rf_model.classes_, dtype=np.int64)

    oob_proba, valid_mask = _compute_rf_oob_probabilities(rf_model, X_train_sel)
    oob_probs_valid = oob_proba[valid_mask]
    y_valid = y_train[valid_mask]

    temp_opt = fit_temperature_from_probabilities(oob_probs_valid, y_valid, classes)
    oob_cal = apply_temperature_scaling(oob_probs_valid, temp_opt)

    ece_raw, _ = compute_expected_calibration_error(oob_probs_valid, y_valid, classes)
    ece_cal, _ = compute_expected_calibration_error(oob_cal, y_valid, classes)

    class_to_col = {int(c): idx for idx, c in enumerate(classes)}
    y_cols = np.array([class_to_col[int(lbl)] for lbl in y_valid], dtype=np.int64)
    y_onehot = np.zeros_like(oob_probs_valid, dtype=np.float64)
    y_onehot[np.arange(len(y_valid)), y_cols] = 1.0
    brier_raw = float(np.mean(np.sum((oob_probs_valid - y_onehot) ** 2, axis=1)))
    brier_cal = float(np.mean(np.sum((oob_cal - y_onehot) ** 2, axis=1)))

    alpha = 1e-3
    n_cls = float(len(classes))
    nll_raw = float(log_loss(y_valid, (oob_probs_valid + alpha) / (1.0 + alpha * n_cls), labels=classes))
    nll_cal = float(log_loss(y_valid, (oob_cal + alpha) / (1.0 + alpha * n_cls), labels=classes))

    payload: dict[str, Any] = {
        "method": "oob_temperature_scaling_brier",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "fitted_on": "X_train (Out-Of-Bag predictions of 500 RF trees — zero test leakage)",
        "n_oob_samples": int(valid_mask.sum()),
        "n_classes": int(len(classes)),
        "temperature": round(float(temp_opt), 6),
        "oob_metrics": {
            "brier_raw": round(brier_raw, 4),
            "brier_calibrated": round(brier_cal, 4),
            "nll_smooth_raw": round(nll_raw, 4),
            "nll_smooth_calibrated": round(nll_cal, 4),
            "ece_raw": round(ece_raw, 4),
            "ece_calibrated": round(ece_cal, 4),
            "mean_top1_prob_raw": round(float(oob_probs_valid.max(axis=1).mean()), 4),
            "mean_top1_prob_calibrated": round(float(oob_cal.max(axis=1).mean()), 4),
        },
    }

    out_path = base_models / "calibration.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_calibration_temperature(
    calibration_path: str | Path | None = None,
) -> tuple[float, dict[str, Any]]:
    """Đọc hệ số nhiệt độ hiệu chuẩn từ ``models/calibration.json`` (fallback an toàn về ``1.0``)."""
    path = Path(calibration_path) if calibration_path is not None else DEFAULT_CALIBRATION_PATH
    if not path.is_file():
        return 1.0, {}

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or "temperature" not in data:
        return 1.0, {}

    temp = float(data["temperature"])
    if not np.isfinite(temp) or temp <= 0.0:
        return 1.0, {}
    return temp, data


def classify_confidence_level(
    calibrated_prob: float,
    lift_vs_random: float,
) -> tuple[str, str]:
    """Phân mức độ tin cậy dễ hiểu dựa trên xác suất hiệu chuẩn & hệ số vượt nền ngẫu nhiên."""
    if calibrated_prob >= 0.45 or lift_vs_random >= 30.0:
        return ("Tin cậy cao", "high")
    if calibrated_prob >= 0.22 or lift_vs_random >= 15.0:
        return ("Tin cậy khá", "medium")
    if calibrated_prob >= 0.10 or lift_vs_random >= 8.0:
        return ("Mức trung bình", "moderate")
    return ("Độ phân tách thấp", "low")


def load_label_map(label_map_path: str | Path | None = None) -> dict[int, str]:
    """Đọc ``models/label_map.json`` và chuẩn hóa khóa thành ``int`` (0..199)."""
    path = Path(label_map_path) if label_map_path is not None else DEFAULT_LABEL_MAP_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp ánh xạ nhãn tại: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Tệp label_map.json không hợp lệ hoặc rỗng: {path}")

    label_map: dict[int, str] = {}
    for k, v in raw.items():
        try:
            class_id = int(k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Khóa class_id không phải số nguyên trong {path}: {k!r}") from exc
        label_map[class_id] = str(v).strip()
    return label_map


def load_bird_info(bird_info_path: str | Path | None = None) -> dict[int, dict[str, Any]]:
    """Đọc ``data/metadata/bird_info.csv`` thành dict tra cứu nhanh theo ``class_id``.

    Nếu tệp chưa tồn tại (ví dụ trong môi trường test cô lập), trả về dict rỗng
    thay vì chặn luồng dự đoán cốt lõi.
    """
    path = Path(bird_info_path) if bird_info_path is not None else DEFAULT_BIRD_INFO_PATH
    if not path.is_file():
        return {}

    df = pd.read_csv(path)
    if "class_id" not in df.columns:
        return {}

    records: dict[int, dict[str, Any]] = {}
    for _, row in df.iterrows():
        class_id = int(row["class_id"])
        raw_attrs = _clean_str(row.get("top_attributes", ""))
        top_attrs = [a.strip() for a in raw_attrs.split(";") if a.strip()]
        attr_scores = parse_attribute_scores(row.get("top_attributes_scores", ""))

        raw_num = row.get("num_images", None)
        num_images = int(raw_num) if pd.notna(raw_num) else None

        records[class_id] = {
            "class_id": class_id,
            "orig_class_id": int(row["orig_class_id"]) if pd.notna(row.get("orig_class_id")) else class_id + 1,
            "raw_class_name": _clean_str(row.get("raw_class_name", "")),
            "display_name": _clean_str(row.get("display_name", "")),
            "scientific_name": _clean_str(row.get("scientific_name", "")),
            "num_images": num_images,
            "top_attributes": top_attrs,
            "top_attributes_scores": attr_scores,
        }
    return records


def load_artifacts(
    models_dir: str | Path | None = None,
    label_map_path: str | Path | None = None,
    bird_info_path: str | Path | None = None,
    calibration_path: str | Path | None = None,
) -> ModelArtifacts:
    """Nạp đồng bộ toàn bộ artifact: scaler, selector IG, RF model, label_map, bird_info & calibration."""
    base_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    lm_path = (
        Path(label_map_path)
        if label_map_path is not None
        else (base_dir / "label_map.json")
    )
    if not lm_path.is_file() and label_map_path is None:
        lm_path = DEFAULT_LABEL_MAP_PATH

    cal_path = (
        Path(calibration_path)
        if calibration_path is not None
        else (base_dir / "calibration.json")
    )

    scaler, selector = load_feature_artifacts(models_dir=base_dir)
    model = load_rf_model(models_dir=base_dir)
    label_map = load_label_map(lm_path)
    bird_info = load_bird_info(bird_info_path)
    cal_temp, cal_meta = load_calibration_temperature(cal_path)

    return ModelArtifacts(
        scaler=scaler,
        selector=selector,
        model=model,
        label_map=label_map,
        bird_info=bird_info,
        models_dir=base_dir,
        calibration_temperature=cal_temp,
        calibration_metadata=cal_meta,
    )


def clamp_bbox(
    bbox: Sequence[float] | None,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Chuẩn hóa và kẹp khung cắt ``(x, y, w, h)`` vào trong biên ảnh ``width x height``.

    - Nếu ``bbox is None``: trả về toàn khung ảnh ``(0, 0, width, height)``.
    - Ngược lại: kẹp tọa độ góc trái-trên về ``[0, width - 1] x [0, height - 1]``
      và bảo đảm ``w >= 1, h >= 1, x + w <= width, y + h <= height``.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Kích thước ảnh không hợp lệ: {width}x{height}")

    if bbox is None:
        return (0, 0, int(width), int(height))

    try:
        x_raw, y_raw, w_raw, h_raw = (float(v) for v in bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bbox phải có dạng (x, y, w, h), nhận được: {bbox!r}") from exc

    if not all(np.isfinite(v) for v in (x_raw, y_raw, w_raw, h_raw)):
        raise ValueError(f"bbox chứa giá trị không hữu hạn: {bbox!r}")
    if w_raw <= 0 or h_raw <= 0:
        raise ValueError(f"bbox phải có chiều rộng và chiều cao dương: {bbox!r}")

    x1 = max(0, min(int(round(x_raw)), width - 1))
    y1 = max(0, min(int(round(y_raw)), height - 1))
    x2 = max(x1 + 1, min(int(round(x_raw + w_raw)), width))
    y2 = max(y1 + 1, min(int(round(y_raw + h_raw)), height))
    return (x1, y1, x2 - x1, y2 - y1)


def coerce_image_to_bgr(
    image_source: str | os.PathLike | bytes | bytearray | memoryview | np.ndarray | Image.Image | object,
) -> np.ndarray:
    """Chuyển mọi nguồn ảnh đầu vào hợp lệ sang mảng BGR ``uint8`` 3 kênh.

    Hỗ trợ:
    - Đường dẫn file (``str`` / ``Path``)
    - ``bytes`` / ``bytearray`` / ``memoryview``
    - File-like object (Streamlit ``UploadedFile``, ``io.BytesIO``)
    - ``PIL.Image.Image`` (tự chuyển mọi mode L/LA/P/RGB/RGBA sang RGB rồi BGR)
    - ``numpy.ndarray`` (BGR 3 kênh, xám 2D, hoặc BGRA 4 kênh)
    """
    if isinstance(image_source, Image.Image):
        rgb = np.asarray(image_source.convert("RGB"), dtype=np.uint8)
        if rgb.size == 0:
            raise ValueError("Ảnh PIL đầu vào rỗng.")
        return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), dtype=np.uint8)

    if isinstance(image_source, np.ndarray):
        arr = image_source
        if arr.size == 0:
            raise ValueError("Mảng ảnh đầu vào rỗng.")
        if arr.dtype != np.uint8:
            if arr.dtype == np.uint16:
                arr = np.rint(arr.astype(np.float32) / 257.0).astype(np.uint8)
            else:
                raise ValueError(
                    f"Mảng ảnh numpy phải có dtype uint8/uint16, nhận được {arr.dtype}."
                )
        if arr.ndim == 2:
            return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 1:
            return np.ascontiguousarray(
                cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR), dtype=np.uint8
            )
        if arr.ndim == 3 and arr.shape[2] == 3:
            return np.ascontiguousarray(arr, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR), dtype=np.uint8)
        raise ValueError(f"Mảng ảnh numpy có shape không hỗ trợ: {arr.shape}")

    if hasattr(image_source, "read"):
        if hasattr(image_source, "seek"):
            try:
                image_source.seek(0)
            except (OSError, ValueError):
                pass
        return load_image_bgr(image_source)

    return load_image_bgr(image_source)


class BirdPredictor:
    """Bộ suy luận đầu-cuối từ ảnh chim bất kỳ tới Top-K loài dự đoán."""

    def __init__(
        self,
        artifacts: ModelArtifacts | None = None,
        *,
        models_dir: str | Path | None = None,
        label_map_path: str | Path | None = None,
        bird_info_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
    ) -> None:
        if artifacts is not None:
            self.artifacts = artifacts
        else:
            self.artifacts = load_artifacts(
                models_dir=models_dir,
                label_map_path=label_map_path,
                bird_info_path=bird_info_path,
                calibration_path=calibration_path,
            )

    @property
    def classes(self) -> np.ndarray:
        return np.asarray(self.artifacts.model.classes_, dtype=np.int64)

    @property
    def temperature(self) -> float:
        return float(self.artifacts.calibration_temperature)

    def _build_prediction_items(
        self,
        probabilities: np.ndarray,
        top_k: int,
    ) -> tuple[list[PredictionItem], np.ndarray, str]:
        if top_k < 1:
            raise ValueError(f"top_k phải >= 1, nhận được {top_k}")

        probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
        classes = self.classes
        n_classes = int(classes.shape[0])
        if probs.shape[0] != n_classes:
            raise RuntimeError(
                f"Độ dài vector xác suất ({probs.shape[0]}) không khớp số lớp ({n_classes})."
            )
        if not np.isfinite(probs).all():
            raise RuntimeError("Vector xác suất dự đoán chứa giá trị NaN hoặc Inf.")

        cal_probs = apply_temperature_scaling(probs, temperature=self.temperature)

        k = min(int(top_k), n_classes)
        # Xếp hạng trên xác suất thô RF (mergesort ổn định); Temperature Scaling bảo toàn thứ hạng này.
        sorted_indices = np.argsort(-probs, kind="mergesort")[:k]

        top_k_raw_sum = float(probs[sorted_indices].sum())
        items: list[PredictionItem] = []
        for rank, idx in enumerate(sorted_indices, start=1):
            i = int(idx)
            class_id = int(classes[i])
            raw_p = float(probs[i])
            cal_p = float(cal_probs[i])
            share = (raw_p / top_k_raw_sum) if top_k_raw_sum > 0.0 else (1.0 / k)
            lift = raw_p * float(n_classes)

            info = self.artifacts.bird_info.get(class_id, {})
            species_name = (
                self.artifacts.label_map.get(class_id)
                or info.get("display_name")
                or f"Class {class_id}"
            )
            items.append(
                PredictionItem(
                    rank=rank,
                    class_id=class_id,
                    species_name=species_name,
                    probability=raw_p,
                    calibrated_probability=cal_p,
                    top_k_share=share,
                    lift_vs_random=lift,
                    raw_class_name=info.get("raw_class_name", ""),
                    scientific_name=info.get("scientific_name", ""),
                    num_images=info.get("num_images"),
                    top_attributes=list(info.get("top_attributes", [])),
                    top_attributes_scores=list(info.get("top_attributes_scores", [])),
                )
            )

        conf_label, _ = classify_confidence_level(
            items[0].calibrated_probability,
            items[0].lift_vs_random,
        )
        return items, cal_probs, conf_label

    def predict_from_features(
        self,
        feature_vector: np.ndarray,
        top_k: int = 3,
    ) -> tuple[list[PredictionItem], np.ndarray, int, dict[str, float]]:
        """Biến đổi vector đặc trưng (2316,) qua Scaler + IG Selector và suy luận RF."""
        vec = np.asarray(feature_vector, dtype=np.float32)
        if vec.ndim == 2 and vec.shape[0] == 1:
            vec = vec[0]
        if vec.ndim != 1:
            raise ValueError(
                f"feature_vector phải là mảng 1D (n_features,), nhận shape={vec.shape}"
            )

        expected_in = int(getattr(self.artifacts.scaler, "n_features_in_", EXPECTED_FEATURE_DIM))
        if vec.shape[0] != expected_in:
            raise ValueError(
                f"Vector đặc trưng phải có đúng {expected_in} chiều, nhận {vec.shape[0]}."
            )

        t0 = time.perf_counter()
        X_selected = transform_features(
            vec,
            scaler=self.artifacts.scaler,
            selector=self.artifacts.selector,
        )
        t_transform = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        proba_2d = self.artifacts.model.predict_proba(X_selected)
        t_predict = (time.perf_counter() - t1) * 1000.0

        probs = np.asarray(proba_2d[0], dtype=np.float64)
        items, _, _ = self._build_prediction_items(probs, top_k=top_k)
        return (
            items,
            probs,
            int(X_selected.shape[1]),
            {"transform": t_transform, "predict": t_predict},
        )

    def predict_from_preprocessed(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        top_k: int = 3,
        *,
        status: str = STATUS_PRECOMPUTED,
    ) -> PredictionResult:
        """Dự đoán từ cặp ảnh BGR (128x128x3) và mask (128x128) đã tiền xử lý sẵn."""
        t_total = time.perf_counter()
        t_ext = time.perf_counter()
        features = extract_features(image_bgr, mask)
        extract_ms = (time.perf_counter() - t_ext) * 1000.0

        items, probs, selected_dim, model_times = self.predict_from_features(
            features, top_k=top_k
        )
        cal_probs = apply_temperature_scaling(probs, temperature=self.temperature)
        conf_label, _ = classify_confidence_level(
            items[0].calibrated_probability,
            items[0].lift_vs_random,
        )
        total_ms = (time.perf_counter() - t_total) * 1000.0

        fg_fraction = float((mask > 0).mean())
        return PredictionResult(
            predictions=items,
            top_k=len(items),
            bbox=(0, 0, TARGET_SIZE, TARGET_SIZE),
            input_size=(TARGET_SIZE, TARGET_SIZE),
            preprocess_status=status,
            processed_image_bgr=np.ascontiguousarray(image_bgr, dtype=np.uint8),
            processed_mask=np.ascontiguousarray(mask, dtype=np.uint8),
            foreground_fraction=fg_fraction,
            raw_feature_dim=int(features.shape[0]),
            selected_feature_dim=selected_dim,
            timings_ms={
                "load": 0.0,
                "preprocess": 0.0,
                "extract": extract_ms,
                "transform": model_times["transform"],
                "predict": model_times["predict"],
                "total": total_ms,
            },
            probabilities=probs,
            temperature=self.temperature,
            calibrated_probabilities=cal_probs,
            confidence_label=conf_label,
        )

    def predict_bgr(
        self,
        bgr: np.ndarray,
        bbox: Sequence[float] | None = None,
        top_k: int = 3,
        *,
        load_ms: float = 0.0,
    ) -> PredictionResult:
        """Chạy trọn bộ pipeline tiền xử lý -> HSV/HOG/LBP -> Scaler -> IG -> RF trên ảnh BGR."""
        t_start = time.perf_counter()
        if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("bgr phải là mảng numpy hình dạng (H, W, 3).")

        height, width = bgr.shape[:2]
        safe_bbox = clamp_bbox(bbox, width=width, height=height)

        t_pre = time.perf_counter()
        prep: PreprocessResult = preprocess_image(bgr, safe_bbox)
        preprocess_ms = (time.perf_counter() - t_pre) * 1000.0

        t_ext = time.perf_counter()
        features = extract_features(prep.image, prep.mask)
        extract_ms = (time.perf_counter() - t_ext) * 1000.0

        items, probs, selected_dim, model_times = self.predict_from_features(
            features, top_k=top_k
        )
        cal_probs = apply_temperature_scaling(probs, temperature=self.temperature)
        conf_label, _ = classify_confidence_level(
            items[0].calibrated_probability,
            items[0].lift_vs_random,
        )
        total_ms = load_ms + (time.perf_counter() - t_start) * 1000.0

        fg_fraction = float((prep.mask > 0).mean())
        return PredictionResult(
            predictions=items,
            top_k=len(items),
            bbox=safe_bbox,
            input_size=(int(width), int(height)),
            preprocess_status=prep.status,
            processed_image_bgr=prep.image,
            processed_mask=prep.mask,
            foreground_fraction=fg_fraction,
            raw_feature_dim=int(features.shape[0]),
            selected_feature_dim=selected_dim,
            timings_ms={
                "load": load_ms,
                "preprocess": preprocess_ms,
                "extract": extract_ms,
                "transform": model_times["transform"],
                "predict": model_times["predict"],
                "total": total_ms,
            },
            probabilities=probs,
            temperature=self.temperature,
            calibrated_probabilities=cal_probs,
            confidence_label=conf_label,
        )

    def predict(
        self,
        image_source: str | os.PathLike | bytes | bytearray | memoryview | np.ndarray | Image.Image | object,
        bbox: Sequence[float] | None = None,
        top_k: int = 3,
    ) -> PredictionResult:
        """Hàm dự đoán chính: nhận mọi loại nguồn ảnh hợp lệ và trả về ``PredictionResult``."""
        t_load = time.perf_counter()
        bgr = coerce_image_to_bgr(image_source)
        load_ms = (time.perf_counter() - t_load) * 1000.0
        return self.predict_bgr(bgr, bbox=bbox, top_k=top_k, load_ms=load_ms)

    def with_top_k(self, result: PredictionResult, top_k: int) -> PredictionResult:
        """Tạo bản kết quả với số lượng ``top_k`` mới từ vector xác suất đã tính (không chạy lại RF)."""
        items, cal_probs, conf_label = self._build_prediction_items(
            result.probabilities,
            top_k=top_k,
        )
        return PredictionResult(
            predictions=items,
            top_k=len(items),
            bbox=result.bbox,
            input_size=result.input_size,
            preprocess_status=result.preprocess_status,
            processed_image_bgr=result.processed_image_bgr,
            processed_mask=result.processed_mask,
            foreground_fraction=result.foreground_fraction,
            raw_feature_dim=result.raw_feature_dim,
            selected_feature_dim=result.selected_feature_dim,
            timings_ms=dict(result.timings_ms),
            probabilities=result.probabilities,
            temperature=self.temperature,
            calibrated_probabilities=cal_probs,
            confidence_label=conf_label,
        )


def predict_image(
    image_source: str | os.PathLike | bytes | bytearray | memoryview | np.ndarray | Image.Image | object,
    bbox: Sequence[float] | None = None,
    top_k: int = 3,
    *,
    models_dir: str | Path | None = None,
    label_map_path: str | Path | None = None,
    bird_info_path: str | Path | None = None,
    calibration_path: str | Path | None = None,
    predictor: BirdPredictor | None = None,
) -> PredictionResult:
    """Hàm tiện ích một lệnh để dự đoán Top-K loài chim cho một ảnh bất kỳ."""
    active_predictor = predictor or BirdPredictor(
        models_dir=models_dir,
        label_map_path=label_map_path,
        bird_info_path=bird_info_path,
        calibration_path=calibration_path,
    )
    return active_predictor.predict(image_source, bbox=bbox, top_k=top_k)


def _format_cli_output(result: PredictionResult) -> str:
    lines = [
        f"Kích thước ảnh đầu vào : {result.input_size[0]} x {result.input_size[1]}",
        f"Khung cắt ROI (x,y,w,h): {result.bbox}",
        f"Trạng thái tiền xử lý  : {result.preprocess_status} "
        f"(tỷ lệ vùng chim: {result.foreground_fraction * 100:.1f}%)",
        f"Số chiều đặc trưng     : {result.raw_feature_dim} -> {result.selected_feature_dim}",
        f"Hiệu chuẩn xác suất    : Temperature T = {result.temperature:.4f} ({result.confidence_label})",
        f"Tổng thời gian suy luận: {result.timings_ms['total']:.1f} ms",
        "",
        f"=== TOP-{result.top_k} LOÀI CHIM DỰ ĐOÁN ===",
    ]
    for item in result.predictions:
        lines.append(
            f"  #{item.rank} | [{item.class_id:03d}] {item.species_name:<30s} | "
            f"Hiệu chuẩn: {item.calibrated_probability * 100:5.2f}% | "
            f"Phiếu RF: {item.probability * 100:5.2f}% ({item.lift_vs_random:4.1f}x) | "
            f"Top-{result.top_k}: {item.top_k_share * 100:5.1f}%"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dự đoán Top-K loài chim (CUB-200-2011) bằng Random Forest."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Đường dẫn tới ảnh chim cần nhận diện.",
    )
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Tùy chọn khung cắt ROI (x y w h) trên ảnh gốc. Bỏ trống nếu dùng toàn ảnh.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Số loài dự đoán trả về (mặc định: 3).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Thư mục chứa scaler.joblib, selector_pca.joblib, rf_model.joblib, label_map.json.",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=DEFAULT_FEATURES_DIR,
        help="Thư mục chứa X_train.npy, y_train.npy (chỉ dùng khi chạy --fit-calibration).",
    )
    parser.add_argument(
        "--fit-calibration",
        action="store_true",
        help="Ước lượng Temperature Scaling trên xác suất OOB tập Train và lưu models/calibration.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Xuất kết quả dưới dạng JSON.",
    )
    args = parser.parse_args()

    if args.fit_calibration:
        summary = fit_and_save_oob_calibration(
            features_dir=args.features_dir,
            models_dir=args.models_dir,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.image is None:
        parser.error("Cần truyền --image <đường_dẫn_ảnh> hoặc --fit-calibration.")

    result = predict_image(
        args.image,
        bbox=args.bbox,
        top_k=args.top_k,
        models_dir=args.models_dir,
    )
    if args.as_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(_format_cli_output(result))


if __name__ == "__main__":
    main()
