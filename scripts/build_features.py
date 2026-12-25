"""Tiền xử lý ảnh CUB-200-2011 và trích xuất đặc trưng HSV + HOG + LBP.

Cách chạy (từ thư mục gốc dự án)::

    python scripts/build_features.py
    python scripts/build_features.py --split train --selection representative-train \
        --processed-dir data/trial/processed --features-dir data/trial/features
    python scripts/build_features.py --csv data/metadata/splits.csv \
        --image-ids 1,47,448

Đầu ra (chỉ công bố sau khi đã ghi xong, đọc lại và kiểm tra):

- ``<processed-dir>/<split>/<image_id>.png``: ảnh BGR 128x128x3 sau tiền xử lý.
- ``<processed-dir>/<split>/masks/<image_id>.png``: mặt nạ 128x128 (0/255).
- ``<features-dir>/X_train.npy``, ``y_train.npy``, ``X_test.npy``, ``y_test.npy``
  (tuỳ tập được chọn): ``float32`` shape ``(N, 2316)`` và ``int64`` shape ``(N,)``.
- ``<features-dir>/index.csv``: ``split, row_index, image_id, class_id, status``.
- ``<features-dir>/timings.csv``: thời gian từng ảnh.
- ``<features-dir>/feature_spec.json``: tham số, phiên bản thư viện, seed, khoảng cột.
- ``<features-dir>/run_summary.json``: thống kê trạng thái/fallback/thời gian.

Mọi tệp được ghi vào thư mục tạm cùng cấp rồi mới thay thế đầu ra cũ sau khi
kiểm tra đạt; nếu lỗi giữa chừng, bộ dữ liệu hoàn chỉnh trước đó được giữ nguyên.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import pandas as pd
import skimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import features as feature_lib  # noqa: E402
from src import preprocessing as prep  # noqa: E402

DEFAULT_CSV = ROOT / "data" / "metadata" / "splits.csv"
DEFAULT_IMAGES_DIR = ROOT / "dataset" / "CUB_200_2011" / "images"
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_FEATURES_DIR = ROOT / "data" / "features"

SPLIT_ORDER = ("train", "test")
SPLIT_VALUES = ("all", "train", "test")
SELECTION_VALUES = ("all", "representative-train")

EXPECTED_FULL_COUNTS = {"train": 9429, "test": 2358}
EXPECTED_FULL_TOTAL = 11787
EXPECTED_FULL_CLASSES = 200

EXPECTED_REPRESENTATIVE_TRAIN = 237
REPRESENTATIVE_EXTRA_IDS = (1564, 3675, 7935, 3568)

REQUIRED_COLUMNS = [
    "image_id",
    "rel_path",
    "class_id",
    "split",
    "width",
    "height",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
]
INDEX_COLUMNS = ["split", "row_index", "image_id", "class_id", "status"]
TIMING_COLUMNS = [
    "split",
    "image_id",
    "status",
    "load_ms",
    "preprocess_ms",
    "extract_ms",
    "save_ms",
    "total_ms",
]
ALLOWED_STATUSES = {
    prep.STATUS_GRABCUT_OK,
    prep.STATUS_FALLBACK_FULL_FRAME,
    prep.STATUS_FALLBACK_EMPTY_MASK,
    prep.STATUS_FALLBACK_GRABCUT_ERROR,
}
FALLBACK_STATUSES = (
    prep.STATUS_FALLBACK_FULL_FRAME,
    prep.STATUS_FALLBACK_EMPTY_MASK,
    prep.STATUS_FALLBACK_GRABCUT_ERROR,
)


class BuildFeaturesError(RuntimeError):
    """Lỗi khi xử lý ảnh hoặc kiểm tra/công bố đầu ra."""


# ---------------------------------------------------------------------------
# Đọc và chọn dữ liệu
# ---------------------------------------------------------------------------


def _coerce_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(bool)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )


def _coerce_int_column(series: pd.Series, name: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="raise")
    if numeric.isna().any():
        bad = int(numeric.isna().sum())
        raise ValueError(f"Cột {name} có {bad} giá trị thiếu/không hợp lệ.")
    values = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or not np.all(values == np.floor(values)):
        raise ValueError(f"Cột {name} phải chứa số nguyên.")
    return numeric.astype(np.int64)


def load_splits_csv(csv_path: Path) -> pd.DataFrame:
    """Đọc và kiểm tra tối thiểu CSV danh sách ảnh (ví dụ ``splits.csv``)."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV rỗng: {csv_path}")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV thiếu cột bắt buộc: {missing} ({csv_path})")

    df = df.copy()
    for col in ("image_id", "class_id", "width", "height"):
        df[col] = _coerce_int_column(df[col], col)

    df["rel_path"] = df["rel_path"].astype(str).str.strip()
    df["split"] = df["split"].astype(str).str.strip()
    if not (df["rel_path"].str.len() > 0).all():
        raise ValueError("CSV có rel_path rỗng.")

    bad_splits = sorted(set(df["split"]) - {"train", "test"})
    if bad_splits:
        raise ValueError(f"CSV có giá trị split không hợp lệ: {bad_splits}")

    dup_ids = df.loc[df["image_id"].duplicated(), "image_id"]
    if not dup_ids.empty:
        raise ValueError(
            f"CSV có image_id trùng: {sorted(set(int(v) for v in dup_ids))[:10]}"
        )

    for col in ("was_clamped", "used_rgb_twin", "is_full_frame"):
        if col in df.columns:
            df[col] = _coerce_bool(df[col])

    return df


def select_rows(
    df: pd.DataFrame,
    *,
    split: str = "all",
    selection: str = "all",
    image_ids: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Lọc theo split/selection/image_ids và sắp theo (split, image_id tăng dần)."""
    if split not in SPLIT_VALUES:
        raise ValueError(f"split phải thuộc {SPLIT_VALUES}, nhận được {split!r}")
    if selection not in SELECTION_VALUES:
        raise ValueError(
            f"selection phải thuộc {SELECTION_VALUES}, nhận được {selection!r}"
        )

    if split == "all":
        scoped = df
    else:
        scoped = df[df["split"] == split]

    if selection == "representative-train":
        if split not in ("all", "train"):
            raise ValueError("selection='representative-train' chỉ dùng cho split train.")
        if image_ids is not None:
            raise ValueError(
                "Không kết hợp --image-ids với --selection representative-train."
            )

        needed = ["was_clamped", "used_rgb_twin", "is_full_frame"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(
                f"selection='representative-train' cần cột {missing} trong CSV."
            )

        train = df[df["split"] == "train"]
        if train.empty:
            raise ValueError("CSV không có ảnh train cho selection='representative-train'.")

        chosen_ids: set[int] = set(
            int(v) for v in train.groupby("class_id")["image_id"].min()
        )
        for col in ("was_clamped", "used_rgb_twin", "is_full_frame"):
            chosen_ids |= set(int(v) for v in train.loc[train[col], "image_id"])
        chosen_ids |= set(REPRESENTATIVE_EXTRA_IDS)

        missing_ids = sorted(chosen_ids - set(int(v) for v in train["image_id"]))
        if missing_ids:
            raise ValueError(
                f"Ảnh cho bộ representative-train không có trong train: {missing_ids}"
            )
        if len(chosen_ids) != EXPECTED_REPRESENTATIVE_TRAIN:
            raise ValueError(
                "Bộ representative-train phải có "
                f"{EXPECTED_REPRESENTATIVE_TRAIN} ảnh, tính được {len(chosen_ids)}."
            )
        scoped = train[train["image_id"].isin(chosen_ids)]

    rows = scoped.copy()

    if image_ids is not None:
        requested = [int(v) for v in image_ids]
        if not requested:
            raise ValueError("Danh sách --image-ids rỗng.")
        requested_set = set(requested)
        missing_csv = sorted(requested_set - set(int(v) for v in df["image_id"]))
        if missing_csv:
            raise ValueError(f"image_id không có trong CSV: {missing_csv}")
        missing_scope = sorted(requested_set - set(int(v) for v in rows["image_id"]))
        if missing_scope:
            raise ValueError(
                f"image_id không thuộc phạm vi đã chọn (split={split}): {missing_scope}"
            )
        rows = rows[rows["image_id"].isin(requested_set)]

    if rows.empty:
        raise ValueError("Không có ảnh nào được chọn để xử lý.")

    rows["_split_order"] = rows["split"].map({"train": 0, "test": 1})
    rows = (
        rows.sort_values(["_split_order", "image_id"], kind="mergesort")
        .drop(columns="_split_order")
        .reset_index(drop=True)
    )
    return rows


# ---------------------------------------------------------------------------
# Ghi tệp và công bố an toàn
# ---------------------------------------------------------------------------


def _write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise BuildFeaturesError(f"Không mã hóa được PNG: {path}")
    encoded.tofile(str(path))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _make_staging_dir(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:8]
    staging = target.parent / f".{target.name}.staging-{os.getpid()}-{token}"
    staging.mkdir(parents=True, exist_ok=False)
    return staging


def _validate_output_dirs(processed_dir: Path, features_dir: Path) -> None:
    if processed_dir == features_dir:
        raise ValueError("processed-dir và features-dir không được trùng nhau.")
    if processed_dir in features_dir.parents or features_dir in processed_dir.parents:
        raise ValueError(
            "processed-dir và features-dir không được lồng nhau: "
            f"{processed_dir} / {features_dir}"
        )
    for target in (processed_dir, features_dir):
        if target.exists() and not target.is_dir():
            raise BuildFeaturesError(f"Đường dẫn đầu ra không phải thư mục: {target}")


def _publish_outputs(
    staging_processed: Path,
    processed_dir: Path,
    staging_features: Path,
    features_dir: Path,
) -> None:
    """Thay thế đầu ra cũ bằng thư mục staging; lỗi thì khôi phục bản cũ."""
    pairs = [
        (staging_processed, processed_dir),
        (staging_features, features_dir),
    ]
    for _, target in pairs:
        if target.exists() and not target.is_dir():
            raise BuildFeaturesError(f"Đường dẫn đầu ra không phải thư mục: {target}")

    token = uuid.uuid4().hex[:8]
    backups: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    try:
        for _, target in pairs:
            if target.exists():
                backup = target.parent / f".{target.name}.backup-{token}"
                target.rename(backup)
                backups.append((backup, target))

        for staging, target in pairs:
            staging.rename(target)
            installed.append(target)
    except Exception:
        for target in reversed(installed):
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
        for backup, target in reversed(backups):
            if backup.exists() and not target.exists():
                try:
                    backup.rename(target)
                except OSError:
                    pass
        raise
    else:
        for backup, _ in backups:
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)


# ---------------------------------------------------------------------------
# Xử lý từng ảnh
# ---------------------------------------------------------------------------


def _process_row(
    row: dict[str, Any], images_dir: Path, staging_processed: Path
) -> tuple[np.ndarray, dict[str, Any]]:
    raw_id = row.get("image_id", "?")
    split = str(row.get("split", "?"))
    rel_path = str(row.get("rel_path", "?"))
    class_id_raw = row.get("class_id", "?")
    class_name_raw = row.get("class_name", "")
    class_name = "" if pd.isna(class_name_raw) else str(class_name_raw)

    try:
        image_id = int(raw_id)
        class_id = int(class_id_raw)
        path = images_dir / rel_path

        t0 = time.perf_counter()
        bgr = prep.load_image_bgr(path)
        t1 = time.perf_counter()

        bbox = (
            float(row["bbox_x"]),
            float(row["bbox_y"]),
            float(row["bbox_w"]),
            float(row["bbox_h"]),
        )
        result = prep.preprocess_image(
            bgr,
            bbox,
            image_id=image_id,
            path=path,
            expected_size=(int(row["width"]), int(row["height"])),
        )
        t2 = time.perf_counter()

        vector = feature_lib.extract_features(result.image, result.mask)
        t3 = time.perf_counter()

        _write_png(staging_processed / split / f"{image_id}.png", result.image)
        _write_png(
            staging_processed / split / "masks" / f"{image_id}.png", result.mask
        )
        t4 = time.perf_counter()
    except BuildFeaturesError:
        raise
    except Exception as exc:
        raise BuildFeaturesError(
            "Xử lý ảnh thất bại: "
            f"split={split}, image_id={raw_id}, class_id={class_id_raw}, "
            f"rel_path={rel_path}, path={images_dir / rel_path}: {exc}"
        ) from exc

    vector = np.asarray(vector, dtype=np.float32)
    if vector.shape != (feature_lib.FEATURE_DIM,) or not np.isfinite(vector).all():
        raise BuildFeaturesError(
            "Vector đặc trưng không hợp lệ: "
            f"split={split}, image_id={image_id}, shape={vector.shape}"
        )

    log: dict[str, Any] = {
        "split": split,
        "image_id": image_id,
        "class_id": class_id,
        "class_name": class_name,
        "rel_path": rel_path,
        "status": result.status,
        "load_ms": (t1 - t0) * 1000.0,
        "preprocess_ms": (t2 - t1) * 1000.0,
        "extract_ms": (t3 - t2) * 1000.0,
        "save_ms": (t4 - t3) * 1000.0,
        "total_ms": (t4 - t0) * 1000.0,
    }
    return vector, log


# ---------------------------------------------------------------------------
# feature_spec.json
# ---------------------------------------------------------------------------


def build_feature_spec() -> dict[str, Any]:
    def slot(name: str) -> dict[str, int]:
        sl = feature_lib.FEATURE_SLICES[name]
        return {"start": int(sl.start), "stop": int(sl.stop), "dim": int(sl.stop - sl.start)}

    return {
        "version": 1,
        "feature_dim": int(feature_lib.FEATURE_DIM),
        "dtype": "float32",
        "seed": int(prep.GRABCUT_SEED),
        "layout": {name: slot(name) for name in feature_lib.FEATURE_SLICES},
        "preprocessing": {
            "target_size": int(prep.TARGET_SIZE),
            "roi_expand_ratio": float(prep.ROI_EXPAND_RATIO),
            "grabcut_iterations": int(prep.GRABCUT_ITERATIONS),
            "grabcut_seed": int(prep.GRABCUT_SEED),
            "min_foreground_fraction": float(prep.MIN_FOREGROUND_FRACTION),
            "gaussian_blur": {"kernel": list(prep.GAUSSIAN_KERNEL), "sigma": 0},
            "clahe": {
                "space": "Lab/L",
                "clip_limit": float(prep.CLAHE_CLIP_LIMIT),
                "tile_grid_size": list(prep.CLAHE_TILE_GRID_SIZE),
            },
            "resize": {
                "aspect_ratio": "preserve",
                "align": "center",
                "pad_value": 0,
                "mask_interpolation": "nearest",
                "background_value": 0,
            },
        },
        "features": {
            "hsv": {
                "space": "HSV (cv2.COLOR_BGR2HSV)",
                "bins": list(feature_lib.HSV_BINS),
                "ranges": list(feature_lib.HSV_RANGES),
                "masked": True,
                "normalization": "L1",
            },
            "hog": {
                "grayscale": "cv2.COLOR_BGR2GRAY",
                "orientations": int(feature_lib.HOG_ORIENTATIONS),
                "pixels_per_cell": list(feature_lib.HOG_PIXELS_PER_CELL),
                "cells_per_block": list(feature_lib.HOG_CELLS_PER_BLOCK),
                "block_norm": feature_lib.HOG_BLOCK_NORM,
                "feature_vector": True,
                "masked": False,
            },
            "lbp": {
                "grayscale": "cv2.COLOR_BGR2GRAY",
                "method": feature_lib.LBP_METHOD,
                "P": int(feature_lib.LBP_NUM_POINTS),
                "R": int(feature_lib.LBP_RADIUS),
                "levels": int(feature_lib.LBP_LEVELS),
                "grid": [int(feature_lib.LBP_GRID_ROWS), int(feature_lib.LBP_GRID_COLS)],
                "region_order": "left-to-right, top-to-bottom",
                "normalization": "L1",
                "empty_region": "ten_zeros",
                "masked": True,
            },
        },
        "libraries": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "scikit-image": skimage.__version__,
            "pandas": pd.__version__,
        },
    }


# ---------------------------------------------------------------------------
# Kiểm tra đầu ra staging trước khi công bố
# ---------------------------------------------------------------------------


def _verify_staging(
    staging_features: Path,
    staging_processed: Path,
    rows: pd.DataFrame,
    *,
    full_official: bool,
) -> None:
    spec_path = staging_features / "feature_spec.json"
    if not spec_path.is_file():
        raise BuildFeaturesError(f"Thiếu feature_spec.json trong staging: {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("feature_dim") != feature_lib.FEATURE_DIM:
        raise BuildFeaturesError("feature_spec.json có feature_dim không khớp.")
    layout = spec.get("layout", {})
    for name, sl in feature_lib.FEATURE_SLICES.items():
        if layout.get(name) != {
            "start": int(sl.start),
            "stop": int(sl.stop),
            "dim": int(sl.stop - sl.start),
        }:
            raise BuildFeaturesError(f"feature_spec.json sai khoảng cột cho {name}.")

    index_path = staging_features / "index.csv"
    timings_path = staging_features / "timings.csv"
    for path in (index_path, timings_path):
        if not path.is_file():
            raise BuildFeaturesError(f"Thiếu tệp trong staging: {path}")

    index_df = pd.read_csv(index_path)
    timings_df = pd.read_csv(timings_path)
    if list(index_df.columns) != INDEX_COLUMNS:
        raise BuildFeaturesError(
            f"index.csv sai cột: {list(index_df.columns)} != {INDEX_COLUMNS}"
        )
    if list(timings_df.columns) != TIMING_COLUMNS:
        raise BuildFeaturesError(
            f"timings.csv sai cột: {list(timings_df.columns)} != {TIMING_COLUMNS}"
        )

    expected_all = rows[["split", "image_id", "class_id"]].copy()
    if len(index_df) != len(expected_all):
        raise BuildFeaturesError(
            f"Số dòng index.csv ({len(index_df)}) khác số ảnh chọn ({len(expected_all)})."
        )
    if index_df["split"].astype(str).tolist() != expected_all["split"].astype(str).tolist():
        raise BuildFeaturesError("Thứ tự split trong index.csv không khớp CSV đã chọn.")
    if [int(v) for v in index_df["image_id"]] != [int(v) for v in expected_all["image_id"]]:
        raise BuildFeaturesError("Thứ tự image_id trong index.csv không khớp (phải tăng dần theo split).")
    if [int(v) for v in index_df["class_id"]] != [int(v) for v in expected_all["class_id"]]:
        raise BuildFeaturesError("class_id trong index.csv không khớp CSV nguồn.")
    bad_status = set(index_df["status"].astype(str)) - ALLOWED_STATUSES
    if bad_status:
        raise BuildFeaturesError(f"index.csv có trạng thái không hợp lệ: {bad_status}")

    if len(timings_df) != len(expected_all):
        raise BuildFeaturesError("Số dòng timings.csv không khớp số ảnh đã xử lý.")
    if (
        [int(v) for v in timings_df["image_id"]]
        != [int(v) for v in expected_all["image_id"]]
    ):
        raise BuildFeaturesError("Thứ tự image_id trong timings.csv không khớp index.csv.")

    all_seen_ids: set[int] = set()
    for split in SPLIT_ORDER:
        expected = rows[rows["split"] == split].sort_values("image_id")
        x_path = staging_features / f"X_{split}.npy"
        y_path = staging_features / f"y_{split}.npy"

        if expected.empty:
            if x_path.exists() or y_path.exists():
                raise BuildFeaturesError(
                    f"Không có ảnh {split} nhưng vẫn tồn tại X/y_{split}.npy."
                )
            continue

        if not x_path.is_file() or not y_path.is_file():
            raise BuildFeaturesError(f"Thiếu tệp đặc trưng cho split={split}.")
        X = np.load(x_path, allow_pickle=False)
        y = np.load(y_path, allow_pickle=False)

        if X.dtype != np.float32:
            raise BuildFeaturesError(f"X_{split}.npy phải là float32, nhận {X.dtype}.")
        if X.shape != (len(expected), feature_lib.FEATURE_DIM):
            raise BuildFeaturesError(
                f"X_{split}.npy phải có shape ({len(expected)}, {feature_lib.FEATURE_DIM}), "
                f"nhận {X.shape}."
            )
        if not np.isfinite(X).all():
            raise BuildFeaturesError(f"X_{split}.npy có giá trị không hữu hạn.")
        if y.dtype != np.int64:
            raise BuildFeaturesError(f"y_{split}.npy phải là int64, nhận {y.dtype}.")
        if y.shape != (len(expected),):
            raise BuildFeaturesError(f"y_{split}.npy sai shape: {y.shape}.")

        expected_y = [int(v) for v in expected["class_id"]]
        if y.tolist() != expected_y:
            raise BuildFeaturesError(
                f"y_{split}.npy không khớp class_id trong CSV tại một số hàng."
            )

        idx_split = index_df[index_df["split"].astype(str) == split].reset_index(drop=True)
        if len(idx_split) != len(expected):
            raise BuildFeaturesError(f"Số dòng index của {split} không khớp số ảnh.")
        if [int(v) for v in idx_split["row_index"]] != list(range(len(expected))):
            raise BuildFeaturesError(f"row_index của {split} phải là 0..{len(expected) - 1}.")
        if [int(v) for v in idx_split["image_id"]] != [int(v) for v in expected["image_id"]]:
            raise BuildFeaturesError(f"image_id trong index của {split} không khớp CSV.")
        if [int(v) for v in idx_split["class_id"]] != expected_y:
            raise BuildFeaturesError(f"class_id trong index của {split} không khớp y_{split}.")
        if not (idx_split["image_id"].astype(np.int64).diff().dropna() > 0).all():
            raise BuildFeaturesError(f"image_id trong {split} phải tăng dần nghiêm ngặt.")
        if set(int(v) for v in idx_split["image_id"]) & all_seen_ids:
            raise BuildFeaturesError("Có image_id trùng giữa train và test.")
        all_seen_ids |= set(int(v) for v in idx_split["image_id"])

        if set(y.tolist()) != set(expected_y):
            raise BuildFeaturesError(f"Tập lớp của y_{split} không khớp CSV.")
        if full_official:
            if len(y) != EXPECTED_FULL_COUNTS[split]:
                raise BuildFeaturesError(
                    f"split={split} phải có {EXPECTED_FULL_COUNTS[split]} ảnh, nhận {len(y)}."
                )
            if set(y.tolist()) != set(range(EXPECTED_FULL_CLASSES)):
                raise BuildFeaturesError(
                    f"split={split} phải đủ {EXPECTED_FULL_CLASSES} lớp 0..199."
                )

        # Đọc lại toàn bộ PNG đã lưu và kiểm tra khớp hợp đồng đầu ra.
        for iid in idx_split["image_id"].astype(int):
            img_path = staging_processed / split / f"{iid}.png"
            mask_path = staging_processed / split / "masks" / f"{iid}.png"
            if not img_path.is_file() or not mask_path.is_file():
                raise BuildFeaturesError(
                    f"Thiếu PNG đầu ra cho split={split}, image_id={iid}."
                )
            img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if img is None or img.shape != (prep.TARGET_SIZE, prep.TARGET_SIZE, 3) or img.dtype != np.uint8:
                raise BuildFeaturesError(
                    f"PNG ảnh không hợp lệ cho split={split}, image_id={iid}: "
                    f"shape={None if img is None else img.shape}."
                )
            if mask is None or mask.ndim != 2 or mask.shape != (prep.TARGET_SIZE, prep.TARGET_SIZE):
                raise BuildFeaturesError(
                    f"PNG mask không hợp lệ cho split={split}, image_id={iid}: "
                    f"shape={None if mask is None else mask.shape}."
                )
            if mask.dtype != np.uint8 or not np.all((mask == 0) | (mask == 255)):
                raise BuildFeaturesError(
                    f"Mask phải là uint8 chỉ chứa 0/255 cho split={split}, image_id={iid}."
                )
            if np.any(img[mask == 0] != 0):
                raise BuildFeaturesError(
                    f"Ảnh vẫn còn điểm ảnh ở nền/vùng đệm cho split={split}, image_id={iid}."
                )

    if full_official:
        if len(rows) != EXPECTED_FULL_TOTAL:
            raise BuildFeaturesError(
                f"Toàn bộ dữ liệu phải có {EXPECTED_FULL_TOTAL} ảnh, nhận {len(rows)}."
            )
        if 3340 in all_seen_ids:
            raise BuildFeaturesError("image_id=3340 (ảnh trùng đã loại) không được có trong đầu ra.")


# ---------------------------------------------------------------------------
# Hàm chính
# ---------------------------------------------------------------------------


def run_build(
    *,
    csv_path: str | os.PathLike = DEFAULT_CSV,
    images_dir: str | os.PathLike = DEFAULT_IMAGES_DIR,
    processed_dir: str | os.PathLike = DEFAULT_PROCESSED_DIR,
    features_dir: str | os.PathLike = DEFAULT_FEATURES_DIR,
    split: str = "all",
    selection: str = "all",
    image_ids: Sequence[int] | None = None,
    progress_every: int = 100,
    quiet: bool = False,
) -> dict[str, Any]:
    """Chạy tiền xử lý + trích xuất đặc trưng và công bố đầu ra an toàn."""
    if progress_every < 1:
        raise ValueError("progress_every phải >= 1.")

    csv_path = Path(csv_path).expanduser().resolve()
    images_dir = Path(images_dir).expanduser().resolve()
    processed_dir = Path(processed_dir).expanduser().resolve()
    features_dir = Path(features_dir).expanduser().resolve()

    df = load_splits_csv(csv_path)
    rows = select_rows(df, split=split, selection=selection, image_ids=image_ids)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {images_dir}")
    _validate_output_dirs(processed_dir, features_dir)

    full_official = (
        split == "all"
        and selection == "all"
        and image_ids is None
        and len(rows) == len(df) == EXPECTED_FULL_TOTAL
        and set(df["split"]) == {"train", "test"}
    )

    staging_processed = _make_staging_dir(processed_dir)
    staging_features = _make_staging_dir(features_dir)
    started = time.perf_counter()
    try:
        vectors_by_split: dict[str, list[np.ndarray]] = {s: [] for s in SPLIT_ORDER}
        labels_by_split: dict[str, list[int]] = {s: [] for s in SPLIT_ORDER}
        index_rows: list[dict[str, Any]] = []
        timing_rows: list[dict[str, Any]] = []
        fallback_cases: list[dict[str, Any]] = []

        total = len(rows)
        if not quiet:
            print(
                f"Bắt đầu xử lý {total} ảnh | csv={csv_path} | images={images_dir}",
                flush=True,
            )
            print(
                f"Đầu ra: processed={processed_dir} | features={features_dir}",
                flush=True,
            )

        for cursor, row in enumerate(rows.to_dict(orient="records"), start=1):
            vector, log = _process_row(row, images_dir, staging_processed)
            split_name = log["split"]
            row_index = len(vectors_by_split[split_name])
            vectors_by_split[split_name].append(vector)
            labels_by_split[split_name].append(int(log["class_id"]))
            index_rows.append(
                {
                    "split": split_name,
                    "row_index": row_index,
                    "image_id": int(log["image_id"]),
                    "class_id": int(log["class_id"]),
                    "status": log["status"],
                }
            )
            timing_rows.append({key: log[key] for key in TIMING_COLUMNS})
            if log["status"] != prep.STATUS_GRABCUT_OK:
                fallback_cases.append(
                    {
                        "split": split_name,
                        "image_id": int(log["image_id"]),
                        "class_id": int(log["class_id"]),
                        "class_name": log["class_name"],
                        "rel_path": log["rel_path"],
                        "status": log["status"],
                    }
                )

            if not quiet and (cursor % progress_every == 0 or cursor == total):
                elapsed = time.perf_counter() - started
                rate = cursor / elapsed if elapsed > 0 else 0.0
                print(
                    f"[{cursor}/{total}] {split_name} image_id={log['image_id']} "
                    f"status={log['status']} | {elapsed:.1f}s | {rate:.2f} ảnh/s",
                    flush=True,
                )

        for split_name in SPLIT_ORDER:
            if not vectors_by_split[split_name]:
                continue
            X = np.stack(vectors_by_split[split_name]).astype(np.float32, copy=False)
            y = np.asarray(labels_by_split[split_name], dtype=np.int64)
            if X.shape != (len(y), feature_lib.FEATURE_DIM):
                raise BuildFeaturesError(
                    f"X_{split_name} có shape bất thường: {X.shape}"
                )
            np.save(staging_features / f"X_{split_name}.npy", X)
            np.save(staging_features / f"y_{split_name}.npy", y)

        index_df = pd.DataFrame(index_rows, columns=INDEX_COLUMNS)
        index_df.to_csv(staging_features / "index.csv", index=False)
        timing_df = pd.DataFrame(timing_rows, columns=TIMING_COLUMNS)
        timing_df.to_csv(staging_features / "timings.csv", index=False)
        _write_json(staging_features / "feature_spec.json", build_feature_spec())

        status_counts = {
            str(k): int(v)
            for k, v in timing_df["status"].value_counts().sort_index().items()
        }
        fallback_counts = {
            status: int(status_counts.get(status, 0)) for status in FALLBACK_STATUSES
        }
        total_ms = float(timing_df["total_ms"].sum())
        mean_ms = float(timing_df["total_ms"].mean())
        median_ms = float(timing_df["total_ms"].median())
        p95_ms = float(timing_df["total_ms"].quantile(0.95))
        estimated_full_seconds = mean_ms * EXPECTED_FULL_TOTAL / 1000.0
        counts_by_split = {
            s: int(len(vectors_by_split[s])) for s in SPLIT_ORDER if vectors_by_split[s]
        }
        summary: dict[str, Any] = {
            "csv": str(csv_path),
            "images_dir": str(images_dir),
            "processed_dir": str(processed_dir),
            "features_dir": str(features_dir),
            "split_filter": split,
            "selection": selection,
            "image_ids_filter": (
                sorted(int(v) for v in image_ids) if image_ids is not None else None
            ),
            "counts": {"total": int(total), "by_split": counts_by_split},
            "status_counts": status_counts,
            "fallback_counts": fallback_counts,
            "fallback_cases": fallback_cases,
            "timings_ms": {
                "total": total_ms,
                "mean": mean_ms,
                "median": median_ms,
                "p95": p95_ms,
                "mean_load": float(timing_df["load_ms"].mean()),
                "mean_preprocess": float(timing_df["preprocess_ms"].mean()),
                "mean_extract": float(timing_df["extract_ms"].mean()),
                "mean_save": float(timing_df["save_ms"].mean()),
                "estimated_full_dataset_seconds": estimated_full_seconds,
                "estimated_full_dataset_minutes": estimated_full_seconds / 60.0,
            },
            "wall_seconds": float(time.perf_counter() - started),
            "full_official": bool(full_official),
        }
        _write_json(staging_features / "run_summary.json", summary)

        _verify_staging(
            staging_features,
            staging_processed,
            rows,
            full_official=full_official,
        )
        _publish_outputs(
            staging_processed, processed_dir, staging_features, features_dir
        )
        return summary
    finally:
        for path in (staging_processed, staging_features):
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)


def _print_summary(summary: dict[str, Any]) -> None:
    counts = summary["counts"]
    print("=== Kết quả build_features ===")
    print(f"Tổng ảnh: {counts['total']} | theo split: {counts['by_split']}")
    print(f"Trạng thái tách nền: {summary['status_counts']}")
    fallback_total = sum(summary["fallback_counts"].values())
    print(f"Số ảnh phải dùng ROI gốc (fallback): {fallback_total}")
    for case in summary["fallback_cases"][:20]:
        print(
            f"  - split={case['split']} image_id={case['image_id']} "
            f"class_id={case['class_id']} status={case['status']} "
            f"rel_path={case['rel_path']}"
        )
    if len(summary["fallback_cases"]) > 20:
        print(f"  ... và {len(summary['fallback_cases']) - 20} trường hợp khác (xem run_summary.json).")
    t = summary["timings_ms"]
    print(
        "Thời gian/ảnh (ms): "
        f"TB={t['mean']:.1f} | trung vị={t['median']:.1f} | p95={t['p95']:.1f} | "
        "TB tải ảnh={:.1f} xử lý={:.1f} đặc trưng={:.1f} ghi={:.1f}".format(
            t["mean_load"], t["mean_preprocess"], t["mean_extract"], t["mean_save"]
        )
    )
    print(
        f"Tổng thời gian xử lý: {t['total'] / 1000.0:.1f}s | "
        f"Ước tính toàn bộ {EXPECTED_FULL_TOTAL} ảnh: "
        f"{t['estimated_full_dataset_minutes']:.1f} phút "
        f"({t['estimated_full_dataset_seconds']:.0f}s)"
    )
    print(
        f"Đã công bố: {summary['processed_dir']} và {summary['features_dir']}"
    )


def _parse_image_ids(text: str) -> list[int]:
    parts = [p.strip() for p in text.split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError(f"--image-ids không hợp lệ: {text!r}")
    try:
        return [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"--image-ids phải là các số nguyên cách nhau bằng dấu phẩy: {text!r}") from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tiền xử lý ảnh và trích xuất vector đặc trưng 2316 chiều cho CUB-200-2011."
        )
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="CSV danh sách ảnh.")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Thư mục gốc chứa ảnh theo rel_path.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Thư mục đầu ra ảnh PNG/mask đã xử lý.",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=DEFAULT_FEATURES_DIR,
        help="Thư mục đầu ra X/y, index, spec, timings.",
    )
    parser.add_argument(
        "--split",
        choices=list(SPLIT_VALUES),
        default="all",
        help="Tập cần xử lý (mặc định all = train + test).",
    )
    parser.add_argument(
        "--selection",
        choices=list(SELECTION_VALUES),
        default="all",
        help="Chọn tập con; 'representative-train' = 237 ảnh train đại diện.",
    )
    parser.add_argument(
        "--image-ids",
        type=str,
        default=None,
        help="Danh sách image_id cách nhau bằng dấu phẩy (ví dụ 1,47,448).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="In tiến độ sau mỗi N ảnh (mặc định 100).",
    )
    parser.add_argument("--quiet", action="store_true", help="Không in tiến độ.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        image_ids = _parse_image_ids(args.image_ids) if args.image_ids is not None else None
        summary = run_build(
            csv_path=args.csv,
            images_dir=args.images_dir,
            processed_dir=args.processed_dir,
            features_dir=args.features_dir,
            split=args.split,
            selection=args.selection,
            image_ids=image_ids,
            progress_every=args.progress_every,
            quiet=args.quiet,
        )
    except Exception as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    raise SystemExit(main())
