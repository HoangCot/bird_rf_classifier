"""Đọc lại đầu ra đầy đủ của ``build_features.py`` và đối chiếu với ``splits.csv``.

Cách chạy (từ thư mục gốc dự án)::

    python scripts/verify_features.py
    python scripts/verify_features.py --recheck all
    python scripts/verify_features.py --report reports/tables/verification_summary.json

Script kiểm tra:

- Đủ 11.787 ảnh (9.429 train / 2.358 test), đủ 200 lớp, không có ID 3340;
- ``index.csv`` đúng thứ tự train rồi test, ``image_id`` tăng dần, khớp CSV;
- ``X_*.npy``/``y_*.npy`` đúng shape, dtype, hữu hạn, nhãn khớp CSV;
- ``timings.csv`` khớp thứ tự/trạng thái, ``feature_spec.json`` đúng quy ước cột;
- ``run_summary.json`` khớp số liệu thực tế;
- Đúng bộ ảnh/mask PNG, mask chỉ chứa 0/255, nền và vùng đệm bằng 0;
- Trích xuất lại từ PNG đã lưu (mẫu hoặc toàn bộ) khớp vector đã lưu
  trong sai số ``atol=1e-6``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_features as bf  # noqa: E402
from src import features as feature_lib  # noqa: E402
from src import preprocessing as prep  # noqa: E402

DEFAULT_CSV = ROOT / "data" / "metadata" / "splits.csv"
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_FEATURES_DIR = ROOT / "data" / "features"

RECHECK_CHOICES = ("none", "sample", "all")
RECHECK_ATOL = 1e-6
SPECIAL_IDS = (1, 47, 272, 448, 1564, 3675, 7935, 3568)


class VerificationError(RuntimeError):
    """Đầu ra không đạt một trong các điều kiện bàn giao."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def _read_spec(features_dir: Path) -> dict[str, Any]:
    path = features_dir / "feature_spec.json"
    _check(path.is_file(), f"Thiếu feature_spec.json: {path}")
    spec = json.loads(path.read_text(encoding="utf-8"))
    _check(spec.get("feature_dim") == feature_lib.FEATURE_DIM, "feature_spec.feature_dim sai.")
    _check(spec.get("dtype") == "float32", "feature_spec.dtype phải là float32.")
    _check(spec.get("seed") == prep.GRABCUT_SEED, "feature_spec.seed phải bằng seed GrabCut.")
    layout = spec.get("layout", {})
    for name, sl in feature_lib.FEATURE_SLICES.items():
        expected = {"start": int(sl.start), "stop": int(sl.stop), "dim": int(sl.stop - sl.start)}
        _check(layout.get(name) == expected, f"feature_spec.layout sai khoảng cột cho {name!r}.")
    preprocessing = spec.get("preprocessing", {})
    _check(preprocessing.get("target_size") == prep.TARGET_SIZE, "feature_spec.target_size sai.")
    _check(preprocessing.get("grabcut_iterations") == prep.GRABCUT_ITERATIONS, "Số vòng GrabCut sai.")
    _check(preprocessing.get("grabcut_seed") == prep.GRABCUT_SEED, "Seed GrabCut sai.")
    _check(
        preprocessing.get("min_foreground_fraction") == prep.MIN_FOREGROUND_FRACTION,
        "Ngưỡng tiền cảnh tối thiểu trong feature_spec sai.",
    )
    return spec


def _load_expected(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = bf.load_splits_csv(csv_path)
    _check(
        len(df) == bf.EXPECTED_FULL_TOTAL,
        f"CSV phải có {bf.EXPECTED_FULL_TOTAL} ảnh, nhận {len(df)}.",
    )
    _check(set(df["split"]) == set(bf.SPLIT_ORDER), f"CSV phải có đủ split {bf.SPLIT_ORDER}.")
    rows = bf.select_rows(df, split="all")
    for split, expected_count in bf.EXPECTED_FULL_COUNTS.items():
        subset = rows[rows["split"] == split]
        _check(len(subset) == expected_count, f"split={split} phải có {expected_count} ảnh, nhận {len(subset)}.")
        _check(
            set(int(v) for v in subset["class_id"]) == set(range(bf.EXPECTED_FULL_CLASSES)),
            f"split={split} phải đủ {bf.EXPECTED_FULL_CLASSES} lớp 0..199.",
        )
    _check(3340 not in set(int(v) for v in rows["image_id"]), "image_id=3340 phải vắng mặt.")
    return df, rows


def _verify_index_and_timings(
    features_dir: Path, rows: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    index_path = features_dir / "index.csv"
    timings_path = features_dir / "timings.csv"
    _check(index_path.is_file(), f"Thiếu index.csv: {index_path}")
    _check(timings_path.is_file(), f"Thiếu timings.csv: {timings_path}")

    index_df = pd.read_csv(index_path)
    timings_df = pd.read_csv(timings_path)
    _check(list(index_df.columns) == bf.INDEX_COLUMNS, f"index.csv sai cột: {list(index_df.columns)}")
    _check(list(timings_df.columns) == bf.TIMING_COLUMNS, f"timings.csv sai cột: {list(timings_df.columns)}")
    _check(len(index_df) == len(rows), f"index.csv có {len(index_df)} dòng, cần {len(rows)}.")

    expected_split_order = ["train"] * bf.EXPECTED_FULL_COUNTS["train"] + ["test"] * bf.EXPECTED_FULL_COUNTS["test"]
    _check(index_df["split"].astype(str).tolist() == expected_split_order, "index.csv phải xếp toàn bộ train rồi test.")
    expected_ids = rows["image_id"].astype(np.int64).tolist()
    _check([int(v) for v in index_df["image_id"]] == expected_ids, "Thứ tự image_id trong index.csv không khớp CSV.")
    expected_classes = rows["class_id"].astype(np.int64).tolist()
    _check([int(v) for v in index_df["class_id"]] == expected_classes, "class_id trong index.csv không khớp CSV.")

    row_index_expected: list[int] = []
    for split in bf.SPLIT_ORDER:
        n = int((rows["split"] == split).sum())
        row_index_expected.extend(range(n))
    _check([int(v) for v in index_df["row_index"]] == row_index_expected, "row_index trong index.csv sai.")

    statuses = index_df["status"].astype(str).tolist()
    bad_status = sorted(set(statuses) - bf.ALLOWED_STATUSES)
    _check(not bad_status, f"index.csv có trạng thái không hợp lệ: {bad_status}")

    _check(len(timings_df) == len(rows), "timings.csv không đủ số dòng.")
    _check([int(v) for v in timings_df["image_id"]] == expected_ids, "Thứ tự image_id trong timings.csv không khớp.")
    _check(timings_df["split"].astype(str).tolist() == expected_split_order, "split trong timings.csv không khớp.")
    _check(timings_df["status"].astype(str).tolist() == statuses, "status trong timings.csv không khớp index.csv.")
    for col in ("load_ms", "preprocess_ms", "extract_ms", "save_ms", "total_ms"):
        values = pd.to_numeric(timings_df[col], errors="raise").to_numpy(dtype=np.float64)
        _check(bool(np.isfinite(values).all()), f"timings.csv cột {col} có giá trị không hữu hạn.")
        _check(bool((values >= 0).all()), f"timings.csv cột {col} có giá trị âm.")
    _check(bool((timings_df["total_ms"].to_numpy(dtype=np.float64) > 0).all()), "total_ms phải > 0.")
    return index_df, timings_df


def _verify_arrays(features_dir: Path, rows: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in bf.SPLIT_ORDER:
        expected = rows[rows["split"] == split]
        x_path = features_dir / f"X_{split}.npy"
        y_path = features_dir / f"y_{split}.npy"
        _check(x_path.is_file(), f"Thiếu {x_path.name}")
        _check(y_path.is_file(), f"Thiếu {y_path.name}")

        X = np.load(x_path, mmap_mode="r", allow_pickle=False)
        y = np.load(y_path, allow_pickle=False)
        n = len(expected)
        _check(X.dtype == np.float32, f"X_{split}.npy phải là float32, nhận {X.dtype}.")
        _check(X.shape == (n, feature_lib.FEATURE_DIM), f"X_{split}.npy sai shape: {X.shape}.")
        _check(y.dtype == np.int64, f"y_{split}.npy phải là int64, nhận {y.dtype}.")
        _check(y.shape == (n,), f"y_{split}.npy sai shape: {y.shape}.")

        expected_y = expected["class_id"].to_numpy(dtype=np.int64)
        _check(np.array_equal(y, expected_y), f"y_{split}.npy không khớp class_id trong CSV.")
        _check(set(y.tolist()) == set(range(bf.EXPECTED_FULL_CLASSES)), f"y_{split}.npy không đủ 200 lớp.")
        _check(bool(np.isfinite(np.asarray(X)).all()), f"X_{split}.npy chứa giá trị không hữu hạn.")

        # Kiểm tra nhanh khối HSV không bị chia cho 0 với mọi hàng.
        hsv_sums = np.asarray(X[:, :512], dtype=np.float64).sum(axis=1)
        _check(bool(np.allclose(hsv_sums, 1.0, atol=1e-5)), f"X_{split}.npy có hàng HSV không chuẩn hóa L1.")
        counts[split] = n
    return counts


def _verify_summary(
    features_dir: Path,
    rows: pd.DataFrame,
    index_df: pd.DataFrame,
    timings_df: pd.DataFrame,
) -> dict[str, Any]:
    path = features_dir / "run_summary.json"
    _check(path.is_file(), f"Thiếu run_summary.json: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    _check(summary.get("full_official") is True, "run_summary.full_official phải là true.")
    _check(
        summary.get("counts") == {
            "total": bf.EXPECTED_FULL_TOTAL,
            "by_split": dict(bf.EXPECTED_FULL_COUNTS),
        },
        "run_summary.counts không khớp 11.787 ảnh (9.429 train / 2.358 test).",
    )

    status_counts = {str(k): int(v) for k, v in timings_df["status"].value_counts().sort_index().items()}
    _check(summary.get("status_counts") == status_counts, "run_summary.status_counts không khớp timings.csv.")
    fallback_counts = {
        status: int(status_counts.get(status, 0)) for status in bf.FALLBACK_STATUSES
    }
    _check(summary.get("fallback_counts") == fallback_counts, "run_summary.fallback_counts không khớp.")

    fallback_df = index_df[~index_df["status"].astype(str).eq(prep.STATUS_GRABCUT_OK)]
    merge_cols = rows[["split", "image_id", "class_id", "class_name", "rel_path"]]
    merged = fallback_df[["split", "image_id", "class_id", "status"]].merge(
        merge_cols, on=["split", "image_id", "class_id"], how="left", validate="one_to_one"
    )
    _check(not merged["rel_path"].isna().any(), "Không đối chiếu được một số ảnh fallback với CSV.")
    fallback_cases = summary.get("fallback_cases", [])
    _check(len(fallback_cases) == len(merged), "run_summary.fallback_cases không đủ số ca fallback.")
    for i, (case, row) in enumerate(zip(fallback_cases, merged.itertuples(index=False))):
        expected = {
            "split": str(row.split),
            "image_id": int(row.image_id),
            "class_id": int(row.class_id),
            "class_name": str(row.class_name),
            "rel_path": str(row.rel_path),
            "status": str(row.status),
        }
        actual = {k: case.get(k) for k in expected}
        _check(actual == expected, f"run_summary.fallback_cases[{i}] không khớp: {actual} != {expected}")

    timings_ms = summary.get("timings_ms", {})
    total_ms = float(timings_df["total_ms"].sum())
    mean_ms = float(timings_df["total_ms"].mean())
    median_ms = float(timings_df["total_ms"].median())
    p95_ms = float(timings_df["total_ms"].quantile(0.95))
    for key, expected in (
        ("total", total_ms),
        ("mean", mean_ms),
        ("median", median_ms),
        ("p95", p95_ms),
        ("mean_load", float(timings_df["load_ms"].mean())),
        ("mean_preprocess", float(timings_df["preprocess_ms"].mean())),
        ("mean_extract", float(timings_df["extract_ms"].mean())),
        ("mean_save", float(timings_df["save_ms"].mean())),
    ):
        _check(
            abs(float(timings_ms.get(key, float("nan"))) - expected) <= 1e-6 * max(1.0, abs(expected)),
            f"run_summary.timings_ms.{key} không khớp timings.csv.",
        )
    _check(float(summary.get("wall_seconds", 0.0)) > 0.0, "run_summary.wall_seconds phải > 0.")
    return summary


def _verify_pngs(processed_dir: Path, rows: pd.DataFrame) -> dict[str, float]:
    _check(processed_dir.is_dir(), f"Không tìm thấy thư mục ảnh đã xử lý: {processed_dir}")
    expected_files: set[str] = set()
    for split in bf.SPLIT_ORDER:
        for iid in rows.loc[rows["split"] == split, "image_id"].astype(int):
            expected_files.add(f"{split}/{iid}.png")
            expected_files.add(f"{split}/masks/{iid}.png")
    actual_files = {p.relative_to(processed_dir).as_posix() for p in processed_dir.rglob("*.png")}
    _check(len(actual_files) == len(expected_files), f"Số PNG thực tế {len(actual_files)} != kỳ vọng {len(expected_files)}.")
    missing = sorted(expected_files - actual_files)
    extra = sorted(actual_files - expected_files)
    _check(not missing, f"Thiếu PNG: {missing[:5]}")
    _check(not extra, f"Thừa PNG không thuộc CSV: {extra[:5]}")

    fg_fractions: list[float] = []
    zero_fg: list[tuple[str, int]] = []
    for split in bf.SPLIT_ORDER:
        split_rows = rows[rows["split"] == split]
        for cursor, iid in enumerate(split_rows["image_id"].astype(int), start=1):
            img_path = processed_dir / split / f"{iid}.png"
            mask_path = processed_dir / split / "masks" / f"{iid}.png"
            image = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            _check(
                image is not None and image.shape == (prep.TARGET_SIZE, prep.TARGET_SIZE, 3) and image.dtype == np.uint8,
                f"PNG ảnh không hợp lệ: split={split}, image_id={iid}.",
            )
            _check(
                mask is not None and mask.ndim == 2 and mask.shape == (prep.TARGET_SIZE, prep.TARGET_SIZE),
                f"PNG mask không hợp lệ: split={split}, image_id={iid}.",
            )
            _check(mask.dtype == np.uint8 and bool(np.isin(mask, (0, 255)).all()), f"Mask không chỉ chứa 0/255: split={split}, image_id={iid}.")
            _check(bool(np.all(image[mask == 0] == 0)), f"Ảnh còn điểm ảnh ở nền/đệm: split={split}, image_id={iid}.")
            fraction = float((mask > 0).mean())
            fg_fractions.append(fraction)
            if fraction == 0.0:
                zero_fg.append((split, iid))
            if cursor % 1000 == 0:
                print(f"  PNG {split}: {cursor}/{len(split_rows)}", flush=True)

    _check(not zero_fg, f"Có mask rỗng: {zero_fg[:5]}")
    return {
        "png_images": int(len(rows)),
        "png_masks": int(len(rows)),
        "min_foreground_fraction": float(min(fg_fractions)),
        "mean_foreground_fraction": float(np.mean(fg_fractions)),
        "median_foreground_fraction": float(np.median(fg_fractions)),
        "max_foreground_fraction": float(max(fg_fractions)),
    }


def _select_recheck_indices(
    rows: pd.DataFrame, index_df: pd.DataFrame, mode: str, sample_size: int
) -> list[int]:
    if mode == "none":
        return []
    n = len(rows)
    positions = np.arange(n, dtype=np.int64)
    if mode == "all":
        return positions.tolist()
    chosen: set[int] = set()
    if sample_size > 0:
        for pos in np.linspace(0, n - 1, num=min(sample_size, n), dtype=np.int64):
            chosen.add(int(pos))
    special = set(SPECIAL_IDS)
    statuses = index_df["status"].astype(str).tolist()
    clamped_col = rows["was_clamped"].astype(bool).tolist() if "was_clamped" in rows else [False] * n
    rgb_twin_col = rows["used_rgb_twin"].astype(bool).tolist() if "used_rgb_twin" in rows else [False] * n
    full_frame_col = rows["is_full_frame"].astype(bool).tolist() if "is_full_frame" in rows else [False] * n
    for pos, image_id in enumerate(rows["image_id"].astype(int)):
        if (
            int(image_id) in special
            or statuses[pos] != prep.STATUS_GRABCUT_OK
            or clamped_col[pos]
            or rgb_twin_col[pos]
            or full_frame_col[pos]
        ):
            chosen.add(int(pos))
    return sorted(chosen)


def _recheck_vectors(
    features_dir: Path,
    processed_dir: Path,
    rows: pd.DataFrame,
    index_df: pd.DataFrame,
    *,
    mode: str,
    sample_size: int,
) -> dict[str, Any]:
    positions = _select_recheck_indices(rows, index_df, mode, sample_size)
    arrays = {
        split: np.load(features_dir / f"X_{split}.npy", mmap_mode="r", allow_pickle=False)
        for split in bf.SPLIT_ORDER
    }
    arr_index_by_pos = np.empty(len(rows), dtype=np.int64)
    counters = {split: 0 for split in bf.SPLIT_ORDER}
    for pos, split in enumerate(rows["split"].astype(str)):
        arr_index_by_pos[pos] = counters[split]
        counters[split] += 1

    max_abs_diff = 0.0
    for cursor, pos in enumerate(positions, start=1):
        row = rows.iloc[pos]
        split = str(row["split"])
        image_id = int(row["image_id"])
        arr_idx = int(arr_index_by_pos[pos])
        image = cv2.imread(str(processed_dir / split / f"{image_id}.png"), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(processed_dir / split / "masks" / f"{image_id}.png"), cv2.IMREAD_UNCHANGED)
        _check(image is not None and mask is not None, f"Không đọc lại được PNG: split={split}, image_id={image_id}.")
        vector = feature_lib.extract_features(image, mask)
        stored = np.asarray(arrays[split][arr_idx], dtype=np.float32)
        _check(vector.shape == stored.shape == (feature_lib.FEATURE_DIM,), f"Vector trích lại sai shape: split={split}, image_id={image_id}.")
        diff = float(np.max(np.abs(vector.astype(np.float64) - stored.astype(np.float64))))
        max_abs_diff = max(max_abs_diff, diff)
        _check(diff <= RECHECK_ATOL, f"Vector trích lại lệch {diff:.3g} > {RECHECK_ATOL}: split={split}, image_id={image_id}.")
        if cursor % 1000 == 0:
            print(f"  Trích lại {cursor}/{len(positions)}", flush=True)
    return {"mode": mode, "checked": len(positions), "max_abs_diff": max_abs_diff, "atol": RECHECK_ATOL}


def verify_all(
    *,
    csv_path: str | Path = DEFAULT_CSV,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    features_dir: str | Path = DEFAULT_FEATURES_DIR,
    recheck: str = "sample",
    sample_size: int = 100,
    quiet: bool = False,
) -> dict[str, Any]:
    if recheck not in RECHECK_CHOICES:
        raise ValueError(f"recheck phải thuộc {RECHECK_CHOICES}, nhận {recheck!r}.")
    if sample_size < 1:
        raise ValueError("sample_size phải >= 1.")

    csv_path = Path(csv_path).expanduser().resolve()
    processed_dir = Path(processed_dir).expanduser().resolve()
    features_dir = Path(features_dir).expanduser().resolve()
    started = time.perf_counter()

    if not quiet:
        print(f"Kiểm tra đầu ra: {features_dir} và {processed_dir}", flush=True)
    _df, rows = _load_expected(csv_path)
    spec = _read_spec(features_dir)
    index_df, timings_df = _verify_index_and_timings(features_dir, rows)
    array_counts = _verify_arrays(features_dir, rows)
    summary = _verify_summary(features_dir, rows, index_df, timings_df)
    png_stats = _verify_pngs(processed_dir, rows)
    recheck_stats = _recheck_vectors(
        features_dir,
        processed_dir,
        rows,
        index_df,
        mode=recheck,
        sample_size=sample_size,
    )

    result: dict[str, Any] = {
        "ok": True,
        "counts": {"total": len(rows), "by_split": array_counts},
        "status_counts": summary["status_counts"],
        "fallback_counts": summary["fallback_counts"],
        "files": {
            "index_rows": int(len(index_df)),
            "timings_rows": int(len(timings_df)),
            **png_stats,
        },
        "feature_spec": {
            "version": spec.get("version"),
            "feature_dim": spec.get("feature_dim"),
            "dtype": spec.get("dtype"),
            "layout": spec.get("layout"),
            "libraries": spec.get("libraries"),
        },
        "timings_ms": summary["timings_ms"],
        "wall_seconds": float(summary["wall_seconds"]),
        "recheck": recheck_stats,
        "verification_seconds": float(time.perf_counter() - started),
    }
    if not quiet:
        print("=== Kết quả kiểm tra đầu ra ===", flush=True)
        print(f"Ảnh: {result['counts']['total']} | theo split: {result['counts']['by_split']}")
        print(f"Trạng thái: {result['status_counts']}")
        print(f"Fallback: {sum(result['fallback_counts'].values())} ảnh ({result['fallback_counts']})")
        print(
            "PNG: {png_images} ảnh + {png_masks} mask | tiền cảnh nhỏ nhất {min_foreground_fraction:.4f}".format(
                **result["files"]
            )
        )
        print(
            "Trích lại: {checked} vector (mode={mode}), lệch lớn nhất {max_abs_diff:.3g}".format(
                **result["recheck"]
            )
        )
        print(f"Thời gian kiểm tra: {result['verification_seconds']:.1f}s")
        print("KẾT LUẬN: ĐẠT — đủ dữ liệu bàn giao.")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Đối chiếu đầu ra build_features với splits.csv.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="CSV danh sách ảnh.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR, help="Thư mục PNG ảnh/mask.")
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR, help="Thư mục đầu ra đặc trưng.")
    parser.add_argument(
        "--recheck",
        choices=list(RECHECK_CHOICES),
        default="sample",
        help="Trích xuất lại từ PNG: sample (mặc định), all hoặc none.",
    )
    parser.add_argument("--sample-size", type=int, default=100, help="Số ảnh mẫu khi --recheck sample.")
    parser.add_argument("--report", type=Path, default=None, help="Ghi kết quả JSON (tuỳ chọn).")
    parser.add_argument("--quiet", action="store_true", help="Không in tiến độ.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        result = verify_all(
            csv_path=args.csv,
            processed_dir=args.processed_dir,
            features_dir=args.features_dir,
            recheck=args.recheck,
            sample_size=args.sample_size,
            quiet=args.quiet,
        )
        if args.report is not None:
            report_path = args.report
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            if not args.quiet:
                print(f"Đã ghi báo cáo: {report_path}")
        return 0
    except Exception as exc:
        print(f"LỖI KIỂM TRA: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    raise SystemExit(main())
