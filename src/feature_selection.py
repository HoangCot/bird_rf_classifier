"""Chuẩn hóa dữ liệu (StandardScaler) và chọn lọc đặc trưng bằng Information Gain.

Module phụ trách bởi Sáng (Thành viên 3):
- Chỉ ``fit`` ``StandardScaler`` và Information Gain (``mutual_info_classif``)
  trên tập Train để tránh rò rỉ dữ liệu (data leakage).
- Lưu ``models/scaler.joblib`` và ``models/selector_pca.joblib`` (chứa thuần
  ``SelectKBest`` — giữ nguyên tên tệp theo quy ước chung của nhóm để
  ``src/compare_models.py``, ``src/evaluate.py`` và ``src/predict.py`` nạp trực
  tiếp bằng ``joblib.load()`` mà không cần sửa code).
"""

from __future__ import annotations

import argparse
from functools import partial
import inspect
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import StandardScaler

# Tích hợp mềm với src/config.py (do Hoàng phụ trách) nếu đã có trong repo.
_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
try:
    from src import config as _cfg  # type: ignore[attr-defined]
except ImportError:
    _cfg = None

PROJECT_ROOT: Path = Path(getattr(_cfg, "PROJECT_ROOT", _DEFAULT_PROJECT_ROOT))
FEATURES_DIR: Path = Path(getattr(_cfg, "FEATURES_DIR", PROJECT_ROOT / "data" / "features"))
MODELS_DIR: Path = Path(getattr(_cfg, "MODELS_DIR", PROJECT_ROOT / "models"))
SCALER_PATH: Path = Path(getattr(_cfg, "SCALER_PATH", MODELS_DIR / "scaler.joblib"))
SELECTOR_PATH: Path = Path(
    getattr(
        _cfg,
        "SELECTOR_PATH",
        getattr(_cfg, "SELECTOR_PCA_PATH", MODELS_DIR / "selector_pca.joblib"),
    )
)
RANDOM_STATE: int = int(getattr(_cfg, "RANDOM_STATE", 42))
EXPECTED_FEATURE_DIM: int = int(getattr(_cfg, "FEATURE_DIM", 2316))
N_CLASSES: int = int(getattr(_cfg, "N_CLASSES", 200))


def _mutual_info_supports_n_jobs() -> bool:
    """Kiểm tra phiên bản scikit-learn hiện tại có hỗ trợ tham số n_jobs hay không."""
    return "n_jobs" in inspect.signature(mutual_info_classif).parameters


def validate_feature_matrix(
    X: Any,
    expected_dim: int | None = None,
    name: str = "X",
) -> np.ndarray:
    """Kiểm tra ma trận đặc trưng 2D, kiểu float32, không chứa NaN/Inf."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} phải là mảng 2 chiều (n_samples, n_features), nhận shape={arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} không được rỗng, nhận shape={arr.shape}")
    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise ValueError(
            f"{name} phải có đúng {expected_dim} chiều đặc trưng, nhận {arr.shape[1]}"
        )
    if not np.isfinite(arr).all():
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        raise ValueError(f"{name} chứa giá trị không hợp lệ: {n_nan} NaN, {n_inf} Inf")
    return arr


def validate_labels(
    y: Any,
    n_samples: int | None = None,
    name: str = "y",
) -> np.ndarray:
    """Kiểm tra vector nhãn nguyên 1D."""
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1 chiều (n_samples,), nhận shape={arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} không được rỗng")
    if n_samples is not None and arr.shape[0] != n_samples:
        raise ValueError(
            f"Số nhãn {name} ({arr.shape[0]}) không khớp số mẫu đặc trưng ({n_samples})"
        )
    if not np.issubdtype(arr.dtype, np.integer):
        if np.issubdtype(arr.dtype, np.floating) and np.all(np.isfinite(arr)) and np.all(arr == np.floor(arr)):
            arr = arr.astype(np.int64)
        else:
            raise ValueError(f"{name} phải là nhãn số nguyên, nhận dtype={arr.dtype}")
    else:
        arr = arr.astype(np.int64, copy=False)
    if int(arr.min()) < 0:
        raise ValueError(f"{name} chứa nhãn âm không hợp lệ: min={int(arr.min())}")
    return arr


def load_feature_arrays(
    features_dir: str | Path | None = None,
    load_test: bool = True,
    expected_dim: int | None = EXPECTED_FEATURE_DIM,
) -> dict[str, np.ndarray]:
    """Đọc các tệp đặc trưng .npy do bước trích xuất đặc trưng xuất ra.

    Kỳ vọng trong ``features_dir`` có:
    - ``X_train.npy`` (N_train, 2316) float32
    - ``y_train.npy`` (N_train,) int
    - ``X_test.npy`` (N_test, 2316) float32 (nếu ``load_test=True``)
    - ``y_test.npy`` (N_test,) int (nếu ``load_test=True``)
    """
    base_dir = Path(features_dir) if features_dir is not None else FEATURES_DIR
    x_train_path = base_dir / "X_train.npy"
    y_train_path = base_dir / "y_train.npy"

    missing = [str(p) for p in (x_train_path, y_train_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Không tìm thấy tệp đặc trưng tập Train. Hãy chạy scripts/build_features.py trước. "
            f"Thiếu: {', '.join(missing)}"
        )

    X_train = validate_feature_matrix(np.load(x_train_path), expected_dim=expected_dim, name="X_train")
    y_train = validate_labels(np.load(y_train_path), n_samples=X_train.shape[0], name="y_train")
    data: dict[str, np.ndarray] = {"X_train": X_train, "y_train": y_train}

    if load_test:
        x_test_path = base_dir / "X_test.npy"
        y_test_path = base_dir / "y_test.npy"
        if x_test_path.is_file() and y_test_path.is_file():
            X_test = validate_feature_matrix(
                np.load(x_test_path),
                expected_dim=X_train.shape[1],
                name="X_test",
            )
            y_test = validate_labels(np.load(y_test_path), n_samples=X_test.shape[0], name="y_test")
            data["X_test"] = X_test
            data["y_test"] = y_test

    return data


def compute_information_gain(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_neighbors: int = 3,
    random_state: int = RANDOM_STATE,
    n_jobs: int | None = -1,
) -> np.ndarray:
    """Tính điểm Information Gain (Mutual Information) trên tập Train.

    Sử dụng ``sklearn.feature_selection.mutual_info_classif`` với ước lượng
    phi tham số k-NN cho đặc trưng liên tục.
    """
    X_valid = validate_feature_matrix(X_train, name="X_train")
    y_valid = validate_labels(y_train, n_samples=X_valid.shape[0], name="y_train")

    kwargs: dict[str, Any] = {
        "discrete_features": False,
        "n_neighbors": int(n_neighbors),
        "copy": True,
        "random_state": int(random_state),
    }
    if n_jobs is not None and _mutual_info_supports_n_jobs():
        kwargs["n_jobs"] = n_jobs

    scores = mutual_info_classif(X_valid, y_valid, **kwargs)
    return np.asarray(scores, dtype=np.float64)


def select_top_k_indices(scores: np.ndarray, k: int | str | None) -> np.ndarray:
    """Trả về chỉ số cột được chọn khớp chính xác thứ tự của SelectKBest.

    ``SelectKBest._get_support_mask()`` chọn ``k`` vị trí lớn nhất bằng
    ``np.argsort(..., kind='mergesort')[-k:]`` rồi giữ nguyên thứ tự cột gốc.
    """
    scores_arr = np.asarray(scores, dtype=np.float64)
    n_features = scores_arr.shape[0]
    if k is None or k == "all":
        return np.arange(n_features, dtype=np.int64)

    k_int = int(k)
    if k_int <= 0:
        raise ValueError(f"ig_k phải là số nguyên dương hoặc None/'all', nhận {k}")
    if k_int >= n_features:
        return np.arange(n_features, dtype=np.int64)

    safe_scores = np.where(np.isnan(scores_arr), np.finfo(np.float64).min, scores_arr)
    top_unsorted = np.argsort(safe_scores, kind="mergesort")[-k_int:]
    return np.sort(top_unsorted).astype(np.int64)


def build_scaler() -> StandardScaler:
    """Khởi tạo bộ chuẩn hóa StandardScaler."""
    return StandardScaler()


def build_ig_selector(
    ig_k: int | str | None = 1100,
    n_features: int | None = None,
    mi_neighbors: int = 3,
    random_state: int = RANDOM_STATE,
    n_jobs: int | None = None,
) -> SelectKBest:
    """Tạo bộ chọn lọc đặc trưng ``SelectKBest`` dùng Information Gain.

    Chỉ sử dụng lớp built-in của ``scikit-learn`` và ``functools.partial``
    nên có thể nạp trực tiếp bằng ``joblib.load()`` từ bất kỳ module nào
    (``predict.py``, ``compare_models.py``, Streamlit app).
    """
    if ig_k is None or ig_k == "all":
        effective_k: int | str = "all"
    else:
        ig_k_int = int(ig_k)
        if ig_k_int <= 0:
            raise ValueError(f"ig_k phải > 0, None hoặc 'all', nhận {ig_k}")
        if n_features is not None and ig_k_int >= n_features:
            effective_k = "all"
        else:
            effective_k = ig_k_int

    mi_kwargs: dict[str, Any] = {
        "discrete_features": False,
        "n_neighbors": int(mi_neighbors),
        "random_state": int(random_state),
    }
    if n_jobs is not None and _mutual_info_supports_n_jobs():
        mi_kwargs["n_jobs"] = n_jobs

    score_func = partial(mutual_info_classif, **mi_kwargs)
    return SelectKBest(score_func=score_func, k=effective_k)


def extract_feature_diagnostics(selector: SelectKBest) -> dict[str, Any]:
    """Trích xuất điểm Information Gain và mặt nạ cột được chọn."""
    info: dict[str, Any] = {
        "ig_scores": None,
        "selected_mask": None,
        "n_features_selected": None,
    }

    if isinstance(selector, SelectKBest) and hasattr(selector, "scores_"):
        mask = selector.get_support()
        info["ig_scores"] = np.asarray(selector.scores_, dtype=np.float64)
        info["selected_mask"] = mask
        info["n_features_selected"] = int(mask.sum())

    return info


def fit_transform_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray | None = None,
    ig_k: int | str | None = 1100,
    mi_neighbors: int = 3,
    random_state: int = RANDOM_STATE,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Fit StandardScaler + Information Gain duy nhất trên X_train và biến đổi Train/Test.

    Trả về dict gồm các artifact đã fit, ma trận sau biến đổi (float32) và điểm IG
    để dùng chung cho ``src/train.py`` và ``src/compare_models.py``.
    """
    X_tr = validate_feature_matrix(X_train, name="X_train")
    y_tr = validate_labels(y_train, n_samples=X_tr.shape[0], name="y_train")

    scaler = build_scaler()
    X_tr_scaled = scaler.fit_transform(X_tr).astype(np.float32, copy=False)

    selector = build_ig_selector(
        ig_k=ig_k,
        n_features=X_tr_scaled.shape[1],
        mi_neighbors=mi_neighbors,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    X_tr_selected = np.asarray(
        selector.fit_transform(X_tr_scaled, y_tr),
        dtype=np.float32,
    )

    diagnostics = extract_feature_diagnostics(selector)
    result: dict[str, Any] = {
        "scaler": scaler,
        "selector": selector,
        "X_train_scaled": X_tr_scaled,
        "X_train_transformed": X_tr_selected,
        "n_features_in": int(X_tr.shape[1]),
        "n_features_out": int(X_tr_selected.shape[1]),
        "ig_scores": diagnostics["ig_scores"],
        "selected_mask": diagnostics["selected_mask"],
    }

    if X_test is not None:
        X_te = validate_feature_matrix(X_test, expected_dim=X_tr.shape[1], name="X_test")
        X_te_scaled = scaler.transform(X_te).astype(np.float32, copy=False)
        X_te_selected = np.asarray(
            selector.transform(X_te_scaled),
            dtype=np.float32,
        )
        result["X_test_scaled"] = X_te_scaled
        result["X_test_transformed"] = X_te_selected

    return result


def transform_features(
    X: Any,
    scaler: StandardScaler,
    selector: SelectKBest | None = None,
) -> np.ndarray:
    """Biến đổi đặc trưng cho suy luận (hỗ trợ cả 1 ảnh 1D lẫn batch 2D)."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    arr = validate_feature_matrix(arr, name="X")

    X_scaled = scaler.transform(arr)
    if selector is not None:
        X_out = selector.transform(X_scaled)
    else:
        X_out = X_scaled
    return np.asarray(X_out, dtype=np.float32)


def save_feature_artifacts(
    scaler: StandardScaler,
    selector: SelectKBest,
    models_dir: str | Path | None = None,
    compress: int = 3,
) -> tuple[Path, Path]:
    """Lưu ``scaler.joblib`` và bộ chọn lọc IG vào ``models/selector_pca.joblib``."""
    out_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler_path = out_dir / "scaler.joblib"
    selector_path = out_dir / "selector_pca.joblib"

    joblib.dump(scaler, scaler_path, compress=compress)
    joblib.dump(selector, selector_path, compress=compress)
    return scaler_path, selector_path


def load_feature_artifacts(
    models_dir: str | Path | None = None,
) -> tuple[StandardScaler, SelectKBest]:
    """Nạp ``scaler.joblib`` và ``selector_pca.joblib`` từ thư mục models."""
    base_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    scaler_path = base_dir / "scaler.joblib"
    selector_path = base_dir / "selector_pca.joblib"

    if not scaler_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy scaler tại: {scaler_path}")
    if not selector_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy bộ chọn lọc đặc trưng tại: {selector_path}")

    scaler = joblib.load(scaler_path)
    selector = joblib.load(selector_path)
    return scaler, selector


def _parse_ig_arg(raw: str | None) -> int | None:
    if raw is None or raw.strip().lower() in ("none", "all"):
        return None
    return int(raw)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit và lưu StandardScaler + Information Gain (SelectKBest) trên tập Train."
    )
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument(
        "--ig-k",
        type=str,
        default="1100",
        help="Số đặc trưng giữ lại sau Information Gain (int hoặc 'all'/'none').",
    )
    parser.add_argument("--mi-neighbors", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    data = load_feature_arrays(features_dir=args.features_dir, load_test=False)
    ig_k = _parse_ig_arg(args.ig_k)

    fitted = fit_transform_features(
        X_train=data["X_train"],
        y_train=data["y_train"],
        ig_k=ig_k,
        mi_neighbors=args.mi_neighbors,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )
    scaler_path, selector_path = save_feature_artifacts(
        scaler=fitted["scaler"],
        selector=fitted["selector"],
        models_dir=args.models_dir,
    )

    print(
        f"Hoàn tất fit đặc trưng: {fitted['n_features_in']} -> "
        f"IG({fitted['n_features_out']})"
    )
    print(f"Đã lưu: {scaler_path}")
    print(f"Đã lưu: {selector_path}")


if __name__ == "__main__":
    main()
