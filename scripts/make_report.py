"""Sinh hình minh họa và bảng thống kê cho báo cáo Mốc 4.

Cách chạy (từ thư mục gốc dự án)::

    python scripts/make_report.py

Đầu ra:
- ``reports/figures/pipeline_steps_id1564.png``: các bước tiền xử lý một ảnh train.
- ``reports/figures/grabcut_fallback_id179.png``: ví dụ GrabCut không dùng được.
- ``reports/tables/*.csv``: thời gian, trạng thái/fallback, số chiều đặc trưng.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import features as feature_lib  # noqa: E402
from src import preprocessing as prep  # noqa: E402

DEFAULT_CSV = ROOT / "data" / "metadata" / "splits.csv"
DEFAULT_IMAGES_DIR = ROOT / "dataset" / "CUB_200_2011" / "images"
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_FEATURES_DIR = ROOT / "data" / "features"
DEFAULT_FIGURES_DIR = ROOT / "reports" / "figures"
DEFAULT_TABLES_DIR = ROOT / "reports" / "tables"

PIPELINE_IMAGE_ID = 1564
FALLBACK_IMAGE_ID = 179

FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (248, 248, 248)
PANEL_BG = (232, 232, 232)
BORDER = (170, 170, 170)
TEXT = (25, 25, 25)
SUBTEXT = (75, 75, 75)
ACCENT = (0, 0, 200)


def _put(
    canvas: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.55,
    color: tuple[int, int, int] = TEXT,
    thickness: int = 1,
) -> None:
    cv2.putText(canvas, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def _fit(
    img: np.ndarray,
    max_w: int,
    max_h: int,
    *,
    nearest: bool = False,
) -> tuple[np.ndarray, float]:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h)
    new_w = max(1, min(max_w, int(round(w * scale))))
    new_h = max(1, min(max_h, int(round(h * scale))))
    if nearest:
        interp = cv2.INTER_NEAREST
    elif scale < 1.0:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, new_h), interpolation=interp), scale


def _draw_bbox(image: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox[0]))))
    y1 = max(0, min(h - 1, int(round(bbox[1]))))
    x2 = max(0, min(w - 1, int(round(bbox[0] + bbox[2]))))
    y2 = max(0, min(h - 1, int(round(bbox[1] + bbox[3]))))
    thickness = max(2, int(round(min(w, h) / 130)))
    cv2.rectangle(out, (x1, y1), (x2, y2), ACCENT, thickness)
    return out


def _make_grid(
    panels: Sequence[tuple[np.ndarray, str]],
    *,
    title: str,
    subtitle: str,
    footer: str,
    cols: int = 3,
    cell_w: int = 340,
    cell_h: int = 290,
    caption_h: int = 30,
) -> np.ndarray:
    rows = (len(panels) + cols - 1) // cols
    margin = 18
    header_h = 66
    inner_margin = 10
    width = margin + cols * (cell_w + margin)
    height = header_h + rows * (cell_h + caption_h + inner_margin) + margin + 34

    canvas = np.full((height, width, 3), BG, dtype=np.uint8)
    _put(canvas, title, (margin, 27), 0.72, TEXT, 2)
    _put(canvas, subtitle, (margin, 51), 0.48, SUBTEXT, 1)

    for index, (image, caption) in enumerate(panels):
        row, col = divmod(index, cols)
        x0 = margin + col * (cell_w + margin)
        y0 = header_h + row * (cell_h + caption_h + inner_margin)
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w, y0 + cell_h), PANEL_BG, -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), BORDER, 1)
        fitted, _ = _fit(image, cell_w - 2 * inner_margin, cell_h - 2 * inner_margin)
        fh, fw = fitted.shape[:2]
        px = x0 + (cell_w - fw) // 2
        py = y0 + (cell_h - fh) // 2
        canvas[py : py + fh, px : px + fw] = fitted
        _put(canvas, caption, (x0 + 2, y0 + cell_h + 20), 0.45, TEXT, 1)

    _put(canvas, footer, (margin, height - 12), 0.42, SUBTEXT, 1)
    return canvas


def _row_for(splits: pd.DataFrame, image_id: int) -> pd.Series:
    rows = splits[splits["image_id"] == image_id]
    if rows.empty:
        raise ValueError(f"Không tìm thấy image_id={image_id} trong splits.csv")
    return rows.iloc[0]


def _load_full_image(row: pd.Series, images_dir: Path) -> np.ndarray:
    return prep.load_image_bgr(images_dir / str(row["rel_path"]))


def _expanded_work(
    image: np.ndarray, bbox: tuple[float, float, float, float]
) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    x1, y1 = int(round(bbox[0])), int(round(bbox[1]))
    x2, y2 = int(round(bbox[0] + bbox[2])), int(round(bbox[1] + bbox[3]))
    box_w, box_h = x2 - x1, y2 - y1
    pad_x = max(1, int(round(box_w * prep.ROI_EXPAND_RATIO)))
    pad_y = max(1, int(round(box_h * prep.ROI_EXPAND_RATIO)))
    wx1, wy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    wx2, wy2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
    work = image[wy1:wy2, wx1:wx2].copy()
    thick = max(2, int(round(min(work.shape[:2]) / 110)))
    cv2.rectangle(work, (x1 - wx1, y1 - wy1), (x2 - wx1 - 1, y2 - wy1 - 1), (0, 200, 0), thick)
    return work, (wx1, wy1, wx2, wy2), (x1, y1, x2, y2)


def make_pipeline_figure(
    splits: pd.DataFrame,
    images_dir: Path,
    processed_dir: Path,
    output_path: Path,
    image_id: int = PIPELINE_IMAGE_ID,
) -> None:
    row = _row_for(splits, image_id)
    split = str(row["split"])
    bbox = (float(row["bbox_x"]), float(row["bbox_y"]), float(row["bbox_w"]), float(row["bbox_h"]))
    image = _load_full_image(row, images_dir)

    x1, y1 = int(round(bbox[0])), int(round(bbox[1]))
    x2, y2 = int(round(bbox[0] + bbox[2])), int(round(bbox[1] + bbox[3]))
    roi = image[y1:y2, x1:x2]
    work, _work_bounds, _roi_bounds = _expanded_work(image, bbox)
    grabcut_fg = prep._grabcut_roi_mask(image, x1, y1, x2, y2)
    grabcut_mask = np.where(grabcut_fg, 255, 0).astype(np.uint8)
    enhanced = prep._smooth_and_enhance(roi)

    final_path = processed_dir / split / f"{image_id}.png"
    mask_path = processed_dir / split / "masks" / f"{image_id}.png"
    final_image = cv2.imread(str(final_path), cv2.IMREAD_COLOR)
    final_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if final_image is None or final_mask is None:
        raise FileNotFoundError(f"Thiếu PNG đầu ra cho image_id={image_id}: {final_path}")

    panels = [
        (_draw_bbox(image, bbox), "1. Original + bbox (red)"),
        (work, "2. Expanded work area (+10% each side, ROI in green)"),
        (grabcut_mask, "3. GrabCut mask in ROI (raw)"),
        (enhanced, "4. ROI after Gaussian Blur 3x3 + CLAHE"),
        (final_image, "5. Final BGR 128x128 (centered, zero-padded)"),
        (final_mask, "6. Final mask 128x128 (255 = bird, 0 = bg/pad)"),
    ]
    title = f"Preprocessing pipeline - train ID {image_id} ({row['class_name']})"
    subtitle = (
        f"orig={row['width']}x{row['height']} | bbox=({x1},{y1},{x2 - x1},{y2 - y1}) | "
        f"ROI={x2 - x1}x{y2 - y1} | GrabCut fg={int(grabcut_fg.sum())}/{grabcut_fg.size} px"
    )
    footer = (
        "Saved outputs: data/processed/<split>/<image_id>.png + masks/<image_id>.png | "
        "background and padded pixels are set to 0"
    )
    figure = _make_grid(panels, title=title, subtitle=subtitle, footer=footer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), figure)


def make_fallback_figure(
    splits: pd.DataFrame,
    images_dir: Path,
    processed_dir: Path,
    output_path: Path,
    image_id: int = FALLBACK_IMAGE_ID,
) -> None:
    row = _row_for(splits, image_id)
    split = str(row["split"])
    bbox = (float(row["bbox_x"]), float(row["bbox_y"]), float(row["bbox_w"]), float(row["bbox_h"]))
    image = _load_full_image(row, images_dir)

    x1, y1 = int(round(bbox[0])), int(round(bbox[1]))
    x2, y2 = int(round(bbox[0] + bbox[2])), int(round(bbox[1] + bbox[3]))
    grabcut_fg = prep._grabcut_roi_mask(image, x1, y1, x2, y2)
    grabcut_mask = np.where(grabcut_fg, 255, 0).astype(np.uint8)

    final_path = processed_dir / split / f"{image_id}.png"
    mask_path = processed_dir / split / "masks" / f"{image_id}.png"
    final_image = cv2.imread(str(final_path), cv2.IMREAD_COLOR)
    final_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if final_image is None or final_mask is None:
        raise FileNotFoundError(f"Thiếu PNG đầu ra cho image_id={image_id}: {final_path}")

    panels = [
        (_draw_bbox(image, bbox), "1. Original + bbox (red)"),
        (grabcut_mask, "2. GrabCut mask in ROI = 0 foreground pixels"),
        (final_image, "3. Final BGR 128x128 (fallback keeps full ROI)"),
        (final_mask, "4. Final mask 128x128 (full ROI marked valid)"),
    ]
    title = f"GrabCut fallback example - train ID {image_id} ({row['class_name']})"
    subtitle = (
        f"orig={row['width']}x{row['height']} | bbox=({x1},{y1},{x2 - x1},{y2 - y1}) | "
        f"raw GrabCut fg={int(grabcut_fg.sum())}/{grabcut_fg.size} px "
        f"({grabcut_fg.mean() * 100:.2f}%) | status=fallback_empty_mask"
    )
    footer = (
        "Reason: GrabCut mask is empty (0 px) -> keep full ROI, mask=255; "
        "background remains visible by design"
    )
    figure = _make_grid(panels, title=title, subtitle=subtitle, footer=footer, cols=2, cell_w=360, cell_h=310)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), figure)


def _timing_row(label: str, values: pd.Series) -> dict[str, object]:
    arr = values.to_numpy(dtype=np.float64)
    return {
        "stage": label,
        "count": int(arr.size),
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p90_ms": round(float(np.quantile(arr, 0.90)), 3),
        "p95_ms": round(float(np.quantile(arr, 0.95)), 3),
        "p99_ms": round(float(np.quantile(arr, 0.99)), 3),
        "max_ms": round(float(arr.max()), 3),
        "total_ms": round(float(arr.sum()), 3),
        "total_seconds": round(float(arr.sum()) / 1000.0, 3),
    }


def make_tables(
    splits: pd.DataFrame,
    features_dir: Path,
    tables_dir: Path,
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    index_df = pd.read_csv(features_dir / "index.csv")
    timings = pd.read_csv(features_dir / "timings.csv")
    if len(index_df) != len(timings):
        raise ValueError("index.csv và timings.csv lệch số dòng.")
    summary = json.loads((features_dir / "run_summary.json").read_text(encoding="utf-8"))

    # 1. Thời gian theo từng công đoạn (toàn bộ 11.787 ảnh).
    stage_cols = [
        ("load_ms", "load_image"),
        ("preprocess_ms", "preprocess_image"),
        ("extract_ms", "extract_features"),
        ("save_ms", "save_png"),
        ("total_ms", "total_per_image"),
    ]
    rows = [_timing_row(label, timings[col]) for col, label in stage_cols]
    pd.DataFrame(rows).to_csv(tables_dir / "timing_summary.csv", index=False)

    # 2. Thời gian theo split.
    rows_split: list[dict[str, object]] = []
    for split in ("train", "test"):
        sub = timings[timings["split"] == split]
        for col, label in stage_cols:
            item = _timing_row(label, sub[col])
            item = {"split": split, **item}
            rows_split.append(item)
    pd.DataFrame(rows_split).to_csv(tables_dir / "timing_by_split.csv", index=False)

    # 3. Thời gian theo trạng thái tách nền.
    rows_status: list[dict[str, object]] = []
    for status, sub in timings.groupby("status", sort=True):
        item = _timing_row(str(status), sub["total_ms"])
        rows_status.append(item)
    pd.DataFrame(rows_status).to_csv(tables_dir / "timing_by_status.csv", index=False)

    # 4. Bảng trạng thái theo split.
    status_rows: list[dict[str, object]] = []
    for split in ("train", "test"):
        sub = index_df[index_df["split"] == split]
        for status, count in sub["status"].astype(str).value_counts().sort_index().items():
            status_rows.append({"split": split, "status": str(status), "count": int(count)})
    for status, count in index_df["status"].astype(str).value_counts().sort_index().items():
        status_rows.append({"split": "all", "status": str(status), "count": int(count)})
    for status, count in summary["fallback_counts"].items():
        fallback_rows = {"split": "all", "status": f"fallback_total:{status}", "count": int(count)}
        status_rows.append(fallback_rows)
    pd.DataFrame(status_rows).to_csv(tables_dir / "status_summary.csv", index=False)

    # 5. Danh sách đầy đủ các ca fallback.
    fallback = index_df[index_df["status"] != prep.STATUS_GRABCUT_OK].copy()
    fallback = fallback.merge(
        splits[["split", "image_id", "class_id", "class_name", "rel_path"]],
        on=["split", "image_id", "class_id"],
        how="left",
        validate="one_to_one",
    )
    fallback = fallback[["split", "image_id", "class_id", "class_name", "status", "rel_path"]]
    fallback["split_order"] = fallback["split"].map({"train": 0, "test": 1})
    fallback = fallback.sort_values(["split_order", "image_id"]).drop(columns="split_order")
    fallback.to_csv(tables_dir / "fallback_cases.csv", index=False)

    # 6. Quy ước cột và phép tính số chiều.
    dims = [
        (
            "HSV",
            feature_lib.FEATURE_SLICES["hsv"],
            "8 x 8 x 8 = 512",
        ),
        (
            "HOG",
            feature_lib.FEATURE_SLICES["hog"],
            "7 x 7 blocks x 2 x 2 cells x 9 orientations = 1764",
        ),
        (
            "LBP",
            feature_lib.FEATURE_SLICES["lbp"],
            "2 x 2 regions x 10 uniform levels = 40",
        ),
    ]
    dim_rows = []
    for name, sl, calc in dims:
        dim_rows.append(
            {
                "block": name,
                "start": int(sl.start),
                "stop": int(sl.stop),
                "dim": int(sl.stop - sl.start),
                "slice": f"{int(sl.start)}:{int(sl.stop)}",
                "calculation": calc,
            }
        )
    dim_rows.append(
        {
            "block": "TOTAL",
            "start": 0,
            "stop": int(feature_lib.FEATURE_DIM),
            "dim": int(feature_lib.FEATURE_DIM),
            "slice": f"0:{int(feature_lib.FEATURE_DIM)}",
            "calculation": "512 + 1764 + 40 = 2316",
        }
    )
    pd.DataFrame(dim_rows).to_csv(tables_dir / "feature_dimensions.csv", index=False)


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Sinh báo cáo hình/bảng cho Mốc 4.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    splits = pd.read_csv(args.csv)
    make_pipeline_figure(
        splits,
        args.images_dir,
        args.processed_dir,
        args.figures_dir / f"pipeline_steps_id{PIPELINE_IMAGE_ID}.png",
    )
    make_fallback_figure(
        splits,
        args.images_dir,
        args.processed_dir,
        args.figures_dir / f"grabcut_fallback_id{FALLBACK_IMAGE_ID}.png",
    )
    make_tables(splits, args.features_dir, args.tables_dir)
    print(f"Đã ghi hình vào {args.figures_dir}")
    print(f"Đã ghi bảng vào {args.tables_dir}")
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    raise SystemExit(main())
