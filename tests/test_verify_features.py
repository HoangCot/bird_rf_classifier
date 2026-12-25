"""Kiểm thử bộ đọc lại đầu ra ``scripts/verify_features.py``."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import pytest

from scripts import verify_features as vf
from src.features import extract_features


def _sample_images() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:128, 0:128]
    bgr = np.zeros((128, 128, 3), dtype=np.uint8)
    bgr[:, :, 0] = (x * 2) % 256
    bgr[:, :, 1] = (y * 2) % 256
    bgr[:, :, 2] = ((x + y) * 2) % 256
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[24:104, 32:96] = 255
    return bgr, mask


def _prepare_verify_fixture(tmp_path):
    bgr, mask = _sample_images()
    processed = tmp_path / "processed"
    features = tmp_path / "features"
    rows = pd.DataFrame(
        [
            {"split": "train", "image_id": 7, "class_id": 2},
            {"split": "train", "image_id": 1564, "class_id": 27},
            {"split": "test", "image_id": 42, "class_id": 1},
        ]
    )
    index_df = pd.DataFrame(
        {
            "split": rows["split"],
            "image_id": rows["image_id"],
            "class_id": rows["class_id"],
            "status": [
                "grabcut_ok",
                "fallback_empty_mask",
                "grabcut_ok",
            ],
        }
    )
    features.mkdir(parents=True, exist_ok=True)
    for split, ids in (("train", [7, 1564]), ("test", [42])):
        split_vectors = []
        (processed / split / "masks").mkdir(parents=True)
        for iid in ids:
            # Mỗi ảnh khác nhau đôi chút để phát hiện lệch hàng.
            img = bgr.copy()
            img[0:8, 0:8] = iid % 256
            image_path = processed / split / f"{iid}.png"
            mask_path = processed / split / "masks" / f"{iid}.png"
            cv2.imwrite(str(image_path), img)
            cv2.imwrite(str(mask_path), mask)
            split_vectors.append(extract_features(img, mask))
        np.save(features / f"X_{split}.npy", np.stack(split_vectors).astype(np.float32))
    return processed, features, rows, index_df


def test_recheck_vectors_all_handles_train_test_and_reports_zero_diff(tmp_path):
    processed, features, rows, index_df = _prepare_verify_fixture(tmp_path)
    result = vf._recheck_vectors(
        features, processed, rows, index_df, mode="all", sample_size=1
    )
    assert result["checked"] == 3
    assert result["max_abs_diff"] == pytest.approx(0.0, abs=1e-7)
    assert result["mode"] == "all"


def test_select_recheck_indices_includes_special_and_fallback_within_range():
    rows = pd.DataFrame(
        [
            {"split": "train", "image_id": 7, "was_clamped": False, "used_rgb_twin": False, "is_full_frame": False},
            {"split": "train", "image_id": 1564, "was_clamped": False, "used_rgb_twin": False, "is_full_frame": False},
            {"split": "train", "image_id": 100, "was_clamped": True, "used_rgb_twin": False, "is_full_frame": False},
            {"split": "test", "image_id": 42, "was_clamped": False, "used_rgb_twin": False, "is_full_frame": False},
        ]
    )
    index_df = pd.DataFrame({"status": ["grabcut_ok", "fallback_empty_mask", "grabcut_ok", "grabcut_ok"]})
    positions = vf._select_recheck_indices(rows, index_df, "sample", sample_size=2)
    assert positions == sorted(set(positions))
    assert all(0 <= p < len(rows) for p in positions)
    assert 1 in positions  # image_id=1564 (special/fallback)
    assert 2 in positions  # clamped
    assert vf._select_recheck_indices(rows, index_df, "none", sample_size=2) == []
    assert vf._select_recheck_indices(rows, index_df, "all", sample_size=2) == [0, 1, 2, 3]


def test_recheck_vectors_detects_misaligned_row(tmp_path):
    processed, features, rows, index_df = _prepare_verify_fixture(tmp_path)
    X_test = np.load(features / "X_test.npy")
    X_test[0, 0] += 1.0
    np.save(features / "X_test.npy", X_test)

    with pytest.raises(vf.VerificationError, match="image_id=42"):
        vf._recheck_vectors(
            features, processed, rows, index_df, mode="all", sample_size=1
        )
