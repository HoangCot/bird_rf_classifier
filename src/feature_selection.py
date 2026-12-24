"""Chuẩn hóa dữ liệu, chọn lọc đặc trưng (Information Gain) và giảm chiều (PCA).

Module phụ trách bởi Sáng (Thành viên 3):
- Chỉ ``fit`` StandardScaler, Information Gain (``mutual_info_classif``) và PCA
  trên tập Train để tránh rò rỉ dữ liệu (data leakage).
- Lưu ``models/scaler.joblib`` và ``models/selector_pca.joblib`` dưới dạng các
  đối tượng thuần của ``scikit-learn`` để ``src/compare_models.py``,
  ``src/evaluate.py`` và ``src/predict.py`` nạp trực tiếp mà không phụ thuộc
  custom class khi unpickle.
"""

from __future__ import annotations

import argparse
from functools import partial
import inspect
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import Pipeline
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
SELECTOR_PCA_PATH: Path = Path(
    getattr(_cfg, "SELECTOR_PCA_PATH", MODELS_DIR / "selector_pca.joblib")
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


def _resolve_pca_step(
    pca_n_components: int | float | None,
    n_samples: int | None = None,
    n_features_after_ig: int | None = None,
    random_state: int = RANDOM_STATE,
) -> PCA | str:
    """Xây dựng bước PCA hợp lệ theo số mẫu và số chiều đầu vào."""
    if pca_n_components is None:
        return "passthrough"

    if isinstance(pca_n_components, float):
        if not (0.0 < pca_n_components < 1.0):
            raise ValueError(
                f"pca_n_components dạng float phải nằm trong (0, 1), nhận {pca_n_components}"
            )
        return PCA(
            n_components=pca_n_components,
            svd_solver="full",
            random_state=int(random_state),
        )

    n_comp = int(pca_n_components)
    if n_comp <= 0:
        raise ValueError(f"pca_n_components dạng int phải > 0, nhận {pca_n_components}")

    bounds = [b for b in (n_samples, n_features_after_ig) if b is not None]
    if bounds:
        n_comp = min(n_comp, min(bounds))

    return PCA(
        n_components=n_comp,
        svd_solver="auto",
        random_state=int(random_state),
    )


def build_selector_pca(
    ig_k: int | str | None = 1200,
    pca_n_components: int | float | None = 0.95,
    n_features: int | None = None,
    n_samples: int | None = None,
    mi_neighbors: int = 3,
    random_state: int = RANDOM_STATE,
    n_jobs: int | None = None,
) -> Pipeline:
    """Tạo Pipeline chuẩn sklearn kết hợp Information Gain (SelectKBest) và PCA.

    Pipeline chỉ sử dụng các lớp built-in của ``scikit-learn`` và ``functools.partial``
    nên có thể nạp lại bằng ``joblib.load('models/selector_pca.joblib')`` từ bất kỳ
    module nào (``predict.py``, ``compare_models.py``, Streamlit app).
    """
    if ig_k is None or ig_k == "all":
        ig_step: Any = "passthrough"
        n_after_ig = n_features
    else:
        ig_k_int = int(ig_k)
        if ig_k_int <= 0:
            raise ValueError(f"ig_k phải > 0, None hoặc 'all', nhận {ig_k}")
        if n_features is not None and ig_k_int >= n_features:
            effective_k: int | str = "all"
            n_after_ig = n_features
        else:
            effective_k = ig_k_int
            n_after_ig = ig_k_int

        mi_kwargs: dict[str, Any] = {
            "discrete_features": False,
            "n_neighbors": int(mi_neighbors),
            "random_state": int(random_state),
        }
        if n_jobs is not None and _mutual_info_supports_n_jobs():
            mi_kwargs["n_jobs"] = n_jobs

        score_func = partial(mutual_info_classif, **mi_kwargs)
        ig_step = SelectKBest(score_func=score_func, k=effective_k)

    pca_step = _resolve_pca_step(
        pca_n_components=pca_n_components,
        n_samples=n_samples,
        n_features_after_ig=n_after_ig,
        random_state=random_state,
    )

    return Pipeline(steps=[("ig", ig_step), ("pca", pca_step)])


def extract_feature_diagnostics(selector_pca: Pipeline) -> dict[str, Any]:
    """Trích xuất thông tin chẩn đoán (điểm IG, số chiều PCA, phương sai giải thích)."""
    info: dict[str, Any] = {
        "used_ig": False,
        "used_pca": False,
        "ig_scores": None,
        "selected_mask": None,
        "n_features_after_ig": None,
        "n_pca_components": None,
        "explained_variance_ratio": None,
        "cumulative_variance": None,
    }

    if not isinstance(selector_pca, Pipeline):
        return info

    ig_step = selector_pca.named_steps.get("ig")
    if isinstance(ig_step, SelectKBest) and hasattr(ig_step, "scores_"):
        mask = ig_step.get_support()
        info["used_ig"] = True
        info["ig_scores"] = np.asarray(ig_step.scores_, dtype=np.float64)
        info["selected_mask"] = mask
        info["n_features_after_ig"] = int(mask.sum())

    pca_step = selector_pca.named_steps.get("pca")
    if isinstance(pca_step, PCA) and hasattr(pca_step, "explained_variance_ratio_"):
        evr = np.asarray(pca_step.explained_variance_ratio_, dtype=np.float64)
        info["used_pca"] = True
        info["n_pca_components"] = int(pca_step.n_components_)
        info["explained_variance_ratio"] = evr
        info["cumulative_variance"] = float(evr.sum())

    return info


def fit_transform_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray | None = None,
    ig_k: int | str | None = 1200,
    pca_n_components: int | float | None = 0.95,
    mi_neighbors: int = 3,
    random_state: int = RANDOM_STATE,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Fit StandardScaler + IG + PCA duy nhất trên X_train và biến đổi Train/Test.

    Trả về dict gồm các artifact đã fit, ma trận sau biến đổi (float32) và thống kê
    chẩn đoán để dùng chung cho ``src/train.py`` và ``src/compare_models.py``.
    """
    X_tr = validate_feature_matrix(X_train, name="X_train")
    y_tr = validate_labels(y_train, n_samples=X_tr.shape[0], name="y_train")

    scaler = build_scaler()
    X_tr_scaled = scaler.fit_transform(X_tr).astype(np.float32, copy=False)

    selector_pca = build_selector_pca(
        ig_k=ig_k,
        pca_n_components=pca_n_components,
        n_features=X_tr_scaled.shape[1],
        n_samples=X_tr_scaled.shape[0],
        mi_neighbors=mi_neighbors,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    X_tr_transformed = np.asarray(
        selector_pca.fit_transform(X_tr_scaled, y_tr),
        dtype=np.float32,
    )

    diagnostics = extract_feature_diagnostics(selector_pca)
    result: dict[str, Any] = {
        "scaler": scaler,
        "selector_pca": selector_pca,
        "X_train_scaled": X_tr_scaled,
        "X_train_transformed": X_tr_transformed,
        "n_features_in": int(X_tr.shape[1]),
        "n_features_after_ig": diagnostics["n_features_after_ig"] or int(X_tr.shape[1]),
        "n_features_out": int(X_tr_transformed.shape[1]),
        "ig_scores": diagnostics["ig_scores"],
        "selected_mask": diagnostics["selected_mask"],
        "explained_variance_ratio": diagnostics["explained_variance_ratio"],
        "cumulative_variance": diagnostics["cumulative_variance"],
    }

    if X_test is not None:
        X_te = validate_feature_matrix(X_test, expected_dim=X_tr.shape[1], name="X_test")
        X_te_scaled = scaler.transform(X_te).astype(np.float32, copy=False)
        X_te_transformed = np.asarray(
            selector_pca.transform(X_te_scaled),
            dtype=np.float32,
        )
        result["X_test_scaled"] = X_te_scaled
        result["X_test_transformed"] = X_te_transformed

    return result


def transform_features(
    X: Any,
    scaler: StandardScaler,
    selector_pca: Pipeline | None = None,
) -> np.ndarray:
    """Biến đổi đặc trưng cho suy luận (hỗ trợ cả 1 ảnh 1D lẫn batch 2D)."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    arr = validate_feature_matrix(arr, name="X")

    X_scaled = scaler.transform(arr)
    if selector_pca is not None:
        X_out = selector_pca.transform(X_scaled)
    else:
        X_out = X_scaled
    return np.asarray(X_out, dtype=np.float32)


def save_feature_artifacts(
    scaler: StandardScaler,
    selector_pca: Pipeline,
    models_dir: str | Path | None = None,
    compress: int = 3,
) -> tuple[Path, Path]:
    """Lưu ``scaler.joblib`` và ``selector_pca.joblib`` vào thư mục models."""
    out_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler_path = out_dir / "scaler.joblib"
    selector_path = out_dir / "selector_pca.joblib"

    joblib.dump(scaler, scaler_path, compress=compress)
    joblib.dump(selector_pca, selector_path, compress=compress)
    return scaler_path, selector_path


def load_feature_artifacts(
    models_dir: str | Path | None = None,
) -> tuple[StandardScaler, Pipeline]:
    """Nạp ``scaler.joblib`` và ``selector_pca.joblib`` từ thư mục models."""
    base_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    scaler_path = base_dir / "scaler.joblib"
    selector_path = base_dir / "selector_pca.joblib"

    if not scaler_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy scaler tại: {scaler_path}")
    if not selector_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy selector_pca tại: {selector_path}")

    scaler = joblib.load(scaler_path)
    selector_pca = joblib.load(selector_path)
    return scaler, selector_pca


def _parse_pca_arg(raw: str | None) -> int | float | None:
    if raw is None or raw.strip().lower() == "none":
        return None
    text = raw.strip()
    val = float(text)
    if "." in text and val >= 1.0:
        raise ValueError(
            f"Tỷ lệ phương sai PCA dạng float phải nằm trong (0, 1), nhận {raw!r}. "
            "Nếu muốn chọn số thành phần nguyên, truyền số nguyên như 256."
        )
    if 0.0 < val < 1.0:
        return val
    return int(val)


def _parse_ig_arg(raw: str | None) -> int | None:
    if raw is None or raw.lower() in ("none", "all"):
        return None
    return int(raw)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit và lưu StandardScaler + Information Gain + PCA trên tập Train."
    )
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument(
        "--ig-k",
        type=str,
        default="1200",
        help="Số đặc trưng giữ lại sau Information Gain (int hoặc 'none').",
    )
    parser.add_argument(
        "--pca-components",
        type=str,
        default="0.95",
        help="Tỷ lệ phương sai (0..1) hoặc số thành phần PCA (int) hoặc 'none'.",
    )
    parser.add_argument("--mi-neighbors", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    data = load_feature_arrays(features_dir=args.features_dir, load_test=False)
    ig_k = _parse_ig_arg(args.ig_k)
    pca_n = _parse_pca_arg(args.pca_components)

    fitted = fit_transform_features(
        X_train=data["X_train"],
        y_train=data["y_train"],
        ig_k=ig_k,
        pca_n_components=pca_n,
        mi_neighbors=args.mi_neighbors,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )
    scaler_path, selector_path = save_feature_artifacts(
        scaler=fitted["scaler"],
        selector_pca=fitted["selector_pca"],
        models_dir=args.models_dir,
    )

    print(
        f"Hoàn tất fit đặc trưng: {fitted['n_features_in']} -> "
        f"IG({fitted['n_features_after_ig']}) -> PCA({fitted['n_features_out']})"
    )
    if fitted["cumulative_variance"] is not None:
        print(f"Tổng phương sai PCA giữ lại: {fitted['cumulative_variance'] * 100:.2f}%")
    print(f"Đã lưu: {scaler_path}")
    print(f"Đã lưu: {selector_path}")


if __name__ == "__main__":
    main()
