"""Kiểm thử ``scripts/build_features.py`` với CSV nhỏ và ảnh giả lập.

Bao gồm kiểm tra thứ tự ID không liên tiếp, train/test xen kẽ, đường dẫn sai
báo rõ ảnh, và lần chạy lỗi không ghi đè bộ dữ liệu hoàn chỉnh trước đó.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts import build_features as bf
from src.features import FEATURE_DIM, extract_features
from src.preprocessing import (
    STATUS_FALLBACK_FULL_FRAME,
    STATUS_GRABCUT_OK,
    TARGET_SIZE,
    load_image_bgr,
    preprocess_image,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_bird_rgb(width: int, height: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = np.empty((height, width, 3), dtype=np.uint8)
    xs = np.linspace(175, 240, width, dtype=np.uint8)
    arr[:] = xs[None, :, None]
    arr[:, :, 1] = np.clip(arr[:, :, 1].astype(np.int16) + 10, 0, 255).astype(np.uint8)
    cv2.ellipse(
        arr,
        (width // 2, height // 2),
        (max(5, width // 5), max(4, height // 4)),
        0,
        0,
        360,
        (45, 85, 155),
        -1,
    )
    noise = rng.integers(0, 12, size=arr.shape, dtype=np.uint8)
    return np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _hidden_entries(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.startswith("."))


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> dict:
    images_dir = tmp_path / "images"
    sub = images_dir / "sp"
    sub.mkdir(parents=True)

    Image.fromarray(_make_bird_rgb(120, 80, 1), mode="RGB").save(sub / "7.png")
    Image.fromarray(_make_bird_rgb(90, 70, 2), mode="RGB").save(sub / "300.jpg", quality=95)
    Image.fromarray(_make_bird_rgb(80, 80, 3), mode="RGB").save(sub / "555.jpg", quality=95)

    gray = np.full((90, 100), 205, dtype=np.uint8)
    gray[20:65, 25:75] = 70
    gray[35:50, 40:60] = 150
    Image.fromarray(gray, mode="L").save(sub / "gray.png")

    rgba = np.zeros((70, 110, 4), dtype=np.uint8)
    rgba[:, :, 0] = 30
    rgba[:, :, 1] = 120
    rgba[:, :, 2] = 210
    rgba[:, :, 3] = 128
    rgba[15:55, 30:80, :3] = (60, 150, 90)
    Image.fromarray(rgba, mode="RGBA").save(sub / "101.png")

    # Thứ tự xen kẽ train/test, image_id không liên tiếp.
    rows = [
        {
            "image_id": 300, "rel_path": "sp/300.jpg", "class_id": 5, "class_name": "Class 5",
            "width": 90, "height": 70, "bbox_x": 20, "bbox_y": 15, "bbox_w": 40, "bbox_h": 30,
            "is_grayscale": False, "used_rgb_twin": False, "is_full_frame": False,
            "was_oob_raw": False, "was_clamped": False, "split": "test",
        },
        {
            "image_id": 7, "rel_path": "sp/7.png", "class_id": 2, "class_name": "Class 2",
            "width": 120, "height": 80, "bbox_x": 30, "bbox_y": 20, "bbox_w": 50, "bbox_h": 35,
            "is_grayscale": False, "used_rgb_twin": False, "is_full_frame": False,
            "was_oob_raw": False, "was_clamped": False, "split": "train",
        },
        {
            "image_id": 42, "rel_path": "sp/gray.png", "class_id": 1, "class_name": "Class 1",
            "width": 100, "height": 90, "bbox_x": 20, "bbox_y": 15, "bbox_w": 45, "bbox_h": 40,
            "is_grayscale": True, "used_rgb_twin": False, "is_full_frame": False,
            "was_oob_raw": False, "was_clamped": False, "split": "test",
        },
        {
            "image_id": 555, "rel_path": "sp/555.jpg", "class_id": 0, "class_name": "Class 0",
            "width": 80, "height": 80, "bbox_x": 0, "bbox_y": 0, "bbox_w": 80, "bbox_h": 80,
            "is_grayscale": False, "used_rgb_twin": False, "is_full_frame": True,
            "was_oob_raw": False, "was_clamped": False, "split": "train",
        },
        {
            "image_id": 101, "rel_path": "sp/101.png", "class_id": 0, "class_name": "Class 0",
            "width": 110, "height": 70, "bbox_x": 15, "bbox_y": 10, "bbox_w": 50, "bbox_h": 35,
            "is_grayscale": False, "used_rgb_twin": False, "is_full_frame": False,
            "was_oob_raw": False, "was_clamped": False, "split": "train",
        },
    ]
    csv_path = tmp_path / "small_splits.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    return {
        "tmp_path": tmp_path,
        "images_dir": images_dir,
        "csv_path": csv_path,
        "df": pd.DataFrame(rows),
    }


def _run(dataset: dict, **overrides):
    kwargs = dict(
        csv_path=dataset["csv_path"],
        images_dir=dataset["images_dir"],
        processed_dir=dataset["tmp_path"] / "processed",
        features_dir=dataset["tmp_path"] / "features",
        quiet=True,
    )
    kwargs.update(overrides)
    return bf.run_build(**kwargs)


def test_build_small_csv_produces_contract_outputs(synthetic_dataset):
    tmp = synthetic_dataset["tmp_path"]
    processed = tmp / "processed"
    features = tmp / "features"

    summary = _run(synthetic_dataset, progress_every=1)

    assert summary["full_official"] is False
    assert summary["counts"] == {"total": 5, "by_split": {"train": 3, "test": 2}}
    assert summary["fallback_counts"][STATUS_FALLBACK_FULL_FRAME] == 1
    assert any(
        c["image_id"] == 555 and c["status"] == STATUS_FALLBACK_FULL_FRAME
        for c in summary["fallback_cases"]
    )

    # --- index.csv: sắp theo split (train trước), image_id tăng dần ---
    index_df = pd.read_csv(features / "index.csv")
    assert list(index_df.columns) == bf.INDEX_COLUMNS
    assert index_df["split"].tolist() == ["train", "train", "train", "test", "test"]
    assert index_df["image_id"].tolist() == [7, 101, 555, 42, 300]
    assert index_df["row_index"].tolist() == [0, 1, 2, 0, 1]
    assert index_df["class_id"].tolist() == [2, 0, 0, 1, 5]
    status_555 = index_df.loc[index_df["image_id"] == 555, "status"].iloc[0]
    assert status_555 == STATUS_FALLBACK_FULL_FRAME

    # --- X/y .npy ---
    X_train = np.load(features / "X_train.npy")
    y_train = np.load(features / "y_train.npy")
    X_test = np.load(features / "X_test.npy")
    y_test = np.load(features / "y_test.npy")

    assert X_train.shape == (3, FEATURE_DIM) and X_train.dtype == np.float32
    assert X_test.shape == (2, FEATURE_DIM) and X_test.dtype == np.float32
    assert y_train.shape == (3,) and y_train.dtype == np.int64
    assert y_test.shape == (2,) and y_test.dtype == np.int64
    assert np.isfinite(X_train).all() and np.isfinite(X_test).all()
    assert y_train.tolist() == [2, 0, 0]
    assert y_test.tolist() == [1, 5]

    # --- PNG ảnh + mask đã lưu ---
    expected_pngs = sorted(
        [
            "train/7.png", "train/masks/7.png",
            "train/101.png", "train/masks/101.png",
            "train/555.png", "train/masks/555.png",
            "test/42.png", "test/masks/42.png",
            "test/300.png", "test/masks/300.png",
        ]
    )
    actual_pngs = sorted(
        p.relative_to(processed).as_posix() for p in processed.rglob("*.png")
    )
    assert actual_pngs == expected_pngs

    for split, ids in (("train", [7, 101, 555]), ("test", [42, 300])):
        X = np.load(features / f"X_{split}.npy")
        for row_index, image_id in enumerate(ids):
            img = cv2.imread(str(processed / split / f"{image_id}.png"), cv2.IMREAD_UNCHANGED)
            mask = cv2.imread(
                str(processed / split / "masks" / f"{image_id}.png"), cv2.IMREAD_UNCHANGED
            )
            assert img.shape == (TARGET_SIZE, TARGET_SIZE, 3) and img.dtype == np.uint8
            assert mask.shape == (TARGET_SIZE, TARGET_SIZE) and mask.dtype == np.uint8
            assert set(np.unique(mask)).issubset({0, 255})
            assert np.all(img[mask == 0] == 0)
            # Đọc lại PNG (lossless) rồi trích xuất lại phải khớp vector đã lưu.
            np.testing.assert_array_equal(X[row_index], extract_features(img, mask))

    # Ảnh full-frame vuông -> mask toàn 255; khớp trực tiếp pipeline gốc.
    mask_555 = cv2.imread(
        str(processed / "train" / "masks" / "555.png"), cv2.IMREAD_UNCHANGED
    )
    assert np.all(mask_555 == 255)

    original = load_image_bgr(synthetic_dataset["images_dir"] / "sp" / "7.png")
    direct = preprocess_image(
        original, (30, 20, 50, 35), image_id=7, expected_size=(120, 80)
    )
    vec_direct = extract_features(direct.image, direct.mask)
    assert np.array_equal(X_train[0], vec_direct)
    saved_7 = cv2.imread(str(processed / "train" / "7.png"), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(saved_7, direct.image)

    # --- timings.csv ---
    timings = pd.read_csv(features / "timings.csv")
    assert list(timings.columns) == bf.TIMING_COLUMNS
    assert timings["image_id"].tolist() == [7, 101, 555, 42, 300]
    assert (timings["total_ms"] > 0).all()
    for col in ("load_ms", "preprocess_ms", "extract_ms", "save_ms", "total_ms"):
        assert np.isfinite(timings[col]).all() and (timings[col] >= 0).all()

    # --- feature_spec.json ---
    spec = json.loads((features / "feature_spec.json").read_text(encoding="utf-8"))
    assert spec["feature_dim"] == 2316
    assert spec["dtype"] == "float32"
    assert spec["seed"] == 42
    assert spec["layout"] == {
        "hsv": {"start": 0, "stop": 512, "dim": 512},
        "hog": {"start": 512, "stop": 2276, "dim": 1764},
        "lbp": {"start": 2276, "stop": 2316, "dim": 40},
    }
    assert spec["preprocessing"]["target_size"] == TARGET_SIZE
    assert spec["preprocessing"]["grabcut_iterations"] == 3
    assert spec["preprocessing"]["grabcut_seed"] == 42
    assert spec["features"]["hsv"]["bins"] == [8, 8, 8]
    assert spec["features"]["hog"]["orientations"] == 9
    assert spec["features"]["lbp"]["levels"] == 10
    assert set(spec["libraries"]) >= {
        "python", "numpy", "opencv", "scikit-image", "pandas",
    }

    # --- run_summary.json và không sót thư mục staging ---
    saved_summary = json.loads((features / "run_summary.json").read_text(encoding="utf-8"))
    assert saved_summary["counts"] == summary["counts"]
    assert saved_summary["status_counts"] == summary["status_counts"]
    t = summary["timings_ms"]
    assert t["estimated_full_dataset_seconds"] == pytest.approx(
        t["mean"] * 11787 / 1000.0
    )
    assert _hidden_entries(tmp) == []


def test_build_with_image_ids_unsorted_mixed_splits(synthetic_dataset):
    tmp = synthetic_dataset["tmp_path"]
    processed = tmp / "processed_ids"
    features = tmp / "features_ids"

    summary = _run(
        synthetic_dataset,
        processed_dir=processed,
        features_dir=features,
        image_ids=[300, 7, 101],
    )

    assert summary["counts"] == {"total": 3, "by_split": {"train": 2, "test": 1}}
    index_df = pd.read_csv(features / "index.csv")
    assert index_df["split"].tolist() == ["train", "train", "test"]
    assert index_df["image_id"].tolist() == [7, 101, 300]
    assert index_df["row_index"].tolist() == [0, 1, 0]
    assert np.load(features / "X_train.npy").shape == (2, FEATURE_DIM)
    assert np.load(features / "X_test.npy").shape == (1, FEATURE_DIM)
    assert not (processed / "test" / "42.png").exists()
    assert not (processed / "train" / "555.png").exists()
    assert _hidden_entries(tmp) == []


def test_failed_run_reports_image_and_preserves_previous_complete_outputs(synthetic_dataset):
    tmp = synthetic_dataset["tmp_path"]
    processed = tmp / "processed"
    features = tmp / "features"

    _run(synthetic_dataset)
    before_processed = _snapshot(processed)
    before_features = _snapshot(features)
    assert _hidden_entries(tmp) == []

    bad_df = synthetic_dataset["df"].copy()
    bad_df.loc[bad_df["image_id"] == 101, "rel_path"] = "sp/khong_ton_tai.png"
    bad_csv = tmp / "bad_splits.csv"
    bad_df.to_csv(bad_csv, index=False)

    with pytest.raises(bf.BuildFeaturesError) as exc_info:
        _run(synthetic_dataset, csv_path=bad_csv)
    message = str(exc_info.value)
    assert "image_id=101" in message
    assert "rel_path=sp/khong_ton_tai.png" in message
    assert "split=train" in message

    # Bộ hoàn chỉnh cũ không bị thay đổi, không sót staging/backup.
    assert _snapshot(processed) == before_processed
    assert _snapshot(features) == before_features
    assert _hidden_entries(tmp) == []

    # Lần chạy lỗi vào thư mục mới cũng không tạo đầu ra dở dang.
    fresh_processed = tmp / "fresh_processed"
    fresh_features = tmp / "fresh_features"
    with pytest.raises(bf.BuildFeaturesError):
        _run(
            synthetic_dataset,
            csv_path=bad_csv,
            processed_dir=fresh_processed,
            features_dir=fresh_features,
        )
    assert not fresh_processed.exists()
    assert not fresh_features.exists()
    assert _hidden_entries(tmp) == []


def test_cli_returns_error_code_with_image_context(synthetic_dataset, capsys):
    tmp = synthetic_dataset["tmp_path"]
    bad_df = synthetic_dataset["df"].copy()
    bad_df.loc[bad_df["image_id"] == 7, "rel_path"] = "sp/missing_7.png"
    bad_csv = tmp / "bad_cli.csv"
    bad_df.to_csv(bad_csv, index=False)

    rc = bf.main(
        [
            "--csv", str(bad_csv),
            "--images-dir", str(synthetic_dataset["images_dir"]),
            "--processed-dir", str(tmp / "cli_proc"),
            "--features-dir", str(tmp / "cli_feat"),
            "--quiet",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "image_id=7" in captured.err
    assert "sp/missing_7.png" in captured.err
    assert not (tmp / "cli_proc").exists()
    assert not (tmp / "cli_feat").exists()


def test_failed_verification_does_not_publish_or_overwrite(synthetic_dataset, monkeypatch):
    tmp = synthetic_dataset["tmp_path"]
    processed = tmp / "processed"
    features = tmp / "features"

    _run(synthetic_dataset)
    before_processed = _snapshot(processed)
    before_features = _snapshot(features)

    def boom(*args, **kwargs):
        raise bf.BuildFeaturesError("giả lập lỗi kiểm tra")

    monkeypatch.setattr(bf, "_verify_staging", boom)
    with pytest.raises(bf.BuildFeaturesError, match="giả lập lỗi kiểm tra"):
        _run(synthetic_dataset)

    assert _snapshot(processed) == before_processed
    assert _snapshot(features) == before_features
    assert _hidden_entries(tmp) == []


def test_cli_subprocess_direct_script_execution(synthetic_dataset):
    tmp = synthetic_dataset["tmp_path"]
    processed = tmp / "sub_proc"
    features = tmp / "sub_feat"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "build_features.py"),
        "--csv", str(synthetic_dataset["csv_path"]),
        "--images-dir", str(synthetic_dataset["images_dir"]),
        "--processed-dir", str(processed),
        "--features-dir", str(features),
        "--image-ids", "7,42",
        "--progress-every", "1",
    ]
    result = subprocess.run(
        cmd,
        cwd=str(tmp),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "Bắt đầu xử lý 2 ảnh" in result.stdout
    assert "[1/2]" in result.stdout and "[2/2]" in result.stdout
    assert "Kết quả build_features" in result.stdout
    assert np.load(features / "X_train.npy").shape == (1, FEATURE_DIM)
    assert np.load(features / "X_test.npy").shape == (1, FEATURE_DIM)
    assert (processed / "train" / "7.png").is_file()
    assert (processed / "test" / "42.png").is_file()


def test_selection_representative_train_union_and_dedup():
    rows = []
    # 200 ảnh min image_id mỗi lớp; lớp 100 dùng 3727 (vừa min vừa clamped).
    for class_id in range(200):
        image_id = 3727 if class_id == 100 else 1000 + class_id
        rows.append(
            {
                "image_id": image_id,
                "class_id": class_id,
                "split": "train",
                "was_clamped": image_id == 3727,
                "used_rgb_twin": False,
                "is_full_frame": False,
            }
        )
    # 26 ảnh clamped mới (tổng cộng 27 ảnh clamped).
    for i in range(26):
        rows.append(
            {
                "image_id": 2000 + i,
                "class_id": i,
                "split": "train",
                "was_clamped": True,
                "used_rgb_twin": False,
                "is_full_frame": False,
            }
        )
    # 6 ảnh RGB twin.
    for i in range(6):
        rows.append(
            {
                "image_id": 3000 + i,
                "class_id": i,
                "split": "train",
                "was_clamped": False,
                "used_rgb_twin": True,
                "is_full_frame": False,
            }
        )
    # 1 ảnh full frame.
    rows.append(
        {
            "image_id": 4000,
            "class_id": 3,
            "split": "train",
            "was_clamped": False,
            "used_rgb_twin": False,
            "is_full_frame": True,
        }
    )
    # 4 ID chỉ định thêm.
    for image_id in bf.REPRESENTATIVE_EXTRA_IDS:
        rows.append(
            {
                "image_id": image_id,
                "class_id": 4,
                "split": "train",
                "was_clamped": False,
                "used_rgb_twin": False,
                "is_full_frame": False,
            }
        )
    # Vài ảnh test không được lọt vào.
    for image_id in (5000, 5001):
        rows.append(
            {
                "image_id": image_id,
                "class_id": 1,
                "split": "test",
                "was_clamped": True,
                "used_rgb_twin": True,
                "is_full_frame": True,
            }
        )
    df = pd.DataFrame(rows)

    selected = bf.select_rows(df, split="all", selection="representative-train")

    assert len(selected) == 237
    assert selected["image_id"].is_unique
    assert selected["image_id"].is_monotonic_increasing
    assert set(selected["split"]) == {"train"}
    assert int((selected["image_id"] == 3727).sum()) == 1
    for image_id in bf.REPRESENTATIVE_EXTRA_IDS:
        assert image_id in set(selected["image_id"])

    with pytest.raises(ValueError):
        bf.select_rows(df, split="test", selection="representative-train")
    with pytest.raises(ValueError):
        bf.select_rows(df, split="train", selection="representative-train", image_ids=[7])
    with pytest.raises(ValueError):
        bf.select_rows(df.drop(columns=["was_clamped"]), selection="representative-train")


def test_csv_and_selection_validation(synthetic_dataset, tmp_path):
    df = synthetic_dataset["df"]
    csv_path = synthetic_dataset["csv_path"]

    with pytest.raises(FileNotFoundError):
        bf.load_splits_csv(tmp_path / "missing.csv")

    df.drop(columns=["bbox_w"]).to_csv(tmp_path / "missing_col.csv", index=False)
    with pytest.raises(ValueError, match="bbox_w"):
        bf.load_splits_csv(tmp_path / "missing_col.csv")

    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    dup.to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(ValueError, match="trùng"):
        bf.load_splits_csv(tmp_path / "dup.csv")

    bad_split = df.copy()
    bad_split.loc[0, "split"] = "val"
    bad_split.to_csv(tmp_path / "bad_split.csv", index=False)
    with pytest.raises(ValueError, match="split"):
        bf.load_splits_csv(tmp_path / "bad_split.csv")

    loaded = bf.load_splits_csv(csv_path)
    with pytest.raises(ValueError, match="không có trong CSV"):
        bf.select_rows(loaded, image_ids=[99999])
    with pytest.raises(ValueError, match="không thuộc phạm vi"):
        bf.select_rows(loaded, split="train", image_ids=[42])
    with pytest.raises(ValueError):
        bf.select_rows(loaded, split="bad")
    with pytest.raises(ValueError):
        bf.select_rows(loaded, selection="bad")

    with pytest.raises(ValueError, match="trùng nhau|lồng nhau"):
        bf.run_build(
            csv_path=csv_path,
            images_dir=synthetic_dataset["images_dir"],
            processed_dir=tmp_path / "same",
            features_dir=tmp_path / "same",
            quiet=True,
        )
