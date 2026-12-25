"""Bộ kiểm thử cho phần chọn lọc đặc trưng (IG/PCA) và huấn luyện Random Forest của Sáng.

Chạy độc lập bằng dữ liệu giả lập (synthetic .npy) mà không cần đợi file thật từ Huân:
    python -m unittest tests/test_training_pipeline.py -v
hoặc:
    pytest tests/test_training_pipeline.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif

from src.feature_selection import (
    EXPECTED_FEATURE_DIM,
    fit_transform_features,
    load_feature_artifacts,
    save_feature_artifacts,
    select_top_k_indices,
    transform_features,
    validate_feature_matrix,
    validate_labels,
)
from src.train import (
    build_rf_classifier,
    compute_classification_metrics,
    load_rf_model,
    save_rf_model,
    train_and_save_best_model,
)


def _make_synthetic_bird_features(
    n_classes: int = 10,
    samples_per_class: int = 12,
    n_features: int = 120,
    n_informative: int = 24,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Tạo dữ liệu giả lập có tín hiệu phân lớp rõ ràng, kiểu float32 giống đầu ra của Huân."""
    rng = np.random.default_rng(seed)
    n_samples = n_classes * samples_per_class
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_features)).astype(np.float32)
    y = np.repeat(np.arange(n_classes, dtype=np.int64), samples_per_class)

    # Cấy tín hiệu phân tách lớp vào nhóm đặc trưng đầu tiên để IG & RF học được
    class_centers = rng.normal(loc=0.0, scale=3.0, size=(n_classes, n_informative)).astype(np.float32)
    for idx in range(n_samples):
        X[idx, :n_informative] += class_centers[y[idx]]

    perm = rng.permutation(n_samples)
    return X[perm], y[perm]


class TestFeatureSelectionAndTraining(unittest.TestCase):
    def test_validate_feature_matrix_and_labels_reject_invalid_inputs(self) -> None:
        X_ok = np.zeros((10, 16), dtype=np.float32)
        y_ok = np.arange(10, dtype=np.int64)
        self.assertEqual(validate_feature_matrix(X_ok, expected_dim=16).dtype, np.float32)
        self.assertEqual(validate_labels(y_ok, n_samples=10).shape, (10,))

        # Sai số chiều
        with self.assertRaises(ValueError):
            validate_feature_matrix(np.zeros((16,), dtype=np.float32))
        with self.assertRaises(ValueError):
            validate_feature_matrix(X_ok, expected_dim=32)

        # Chứa NaN hoặc Inf
        X_nan = X_ok.copy()
        X_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_feature_matrix(X_nan)

        X_inf = X_ok.copy()
        X_inf[1, 2] = np.inf
        with self.assertRaises(ValueError):
            validate_feature_matrix(X_inf)

        # Nhãn lệch số lượng hoặc chứa giá trị âm
        with self.assertRaises(ValueError):
            validate_labels(y_ok[:5], n_samples=10)
        with self.assertRaises(ValueError):
            validate_labels(np.array([-1, 0, 1]), n_samples=3)

    def test_fit_transform_has_no_test_leakage_and_matches_cub_dim(self) -> None:
        X_train, y_train = _make_synthetic_bird_features(
            n_classes=8,
            samples_per_class=8,
            n_features=EXPECTED_FEATURE_DIM,
            n_informative=40,
            seed=101,
        )
        # Cố tình tạo X_test có phân bố lệch rất xa (+1000) để kiểm chứng scaler không fit trên Test
        X_test = (X_train[:16] + 1000.0).astype(np.float32)

        res = fit_transform_features(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            ig_k=600,
            pca_n_components=0.95,
            random_state=42,
            n_jobs=1,
        )

        np.testing.assert_allclose(
            res["scaler"].mean_,
            X_train.mean(axis=0),
            rtol=1e-4,
            atol=1e-4,
        )
        self.assertEqual(res["n_features_in"], EXPECTED_FEATURE_DIM)
        self.assertEqual(res["n_features_after_ig"], 600)
        self.assertGreater(res["n_features_out"], 0)
        self.assertLessEqual(res["n_features_out"], min(X_train.shape[0], 600))
        self.assertEqual(res["X_train_transformed"].dtype, np.float32)
        self.assertEqual(res["X_test_transformed"].dtype, np.float32)
        self.assertEqual(res["X_test_transformed"].shape[1], res["n_features_out"])
        self.assertEqual(res["ig_scores"].shape, (EXPECTED_FEATURE_DIM,))
        self.assertGreaterEqual(res["cumulative_variance"], 0.95 - 1e-6)
        self.assertTrue(np.isfinite(res["X_train_transformed"]).all())
        self.assertTrue(np.isfinite(res["X_test_transformed"]).all())

    def test_select_top_k_indices_matches_sklearn_selectkbest(self) -> None:
        X, y = _make_synthetic_bird_features(
            n_classes=5,
            samples_per_class=10,
            n_features=40,
            n_informative=10,
            seed=7,
        )
        k = 15
        scores = mutual_info_classif(X, y, discrete_features=False, n_neighbors=3, random_state=42)
        custom_idx = select_top_k_indices(scores, k=k)

        selector = SelectKBest(
            score_func=lambda a, b: mutual_info_classif(
                a, b, discrete_features=False, n_neighbors=3, random_state=42
            ),
            k=k,
        )
        selector.fit(X, y)
        sklearn_idx = np.flatnonzero(selector.get_support())

        np.testing.assert_array_equal(custom_idx, sklearn_idx)

    def test_joblib_roundtrip_and_predict_contract(self) -> None:
        X_train, y_train = _make_synthetic_bird_features(
            n_classes=6,
            samples_per_class=10,
            n_features=100,
            n_informative=20,
            seed=21,
        )
        fitted = fit_transform_features(
            X_train=X_train,
            y_train=y_train,
            ig_k=50,
            pca_n_components=16,
            random_state=42,
            n_jobs=1,
        )
        rf = build_rf_classifier(
            {"n_estimators": 30, "max_depth": 10, "max_features": "sqrt"},
            random_state=42,
            n_jobs=1,
        )
        rf.fit(fitted["X_train_transformed"], y_train)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_models = Path(tmp_dir)
            scaler_p, selector_p = save_feature_artifacts(
                fitted["scaler"], fitted["selector_pca"], models_dir=tmp_models
            )
            rf_p = save_rf_model(rf, models_dir=tmp_models)

            self.assertTrue(scaler_p.is_file())
            self.assertTrue(selector_p.is_file())
            self.assertTrue(rf_p.is_file())

            # Nạp lại trực tiếp qua joblib.load giống hệt hợp đồng với Huy (src/predict.py)
            loaded_scaler, loaded_selector = load_feature_artifacts(models_dir=tmp_models)
            loaded_rf = load_rf_model(models_dir=tmp_models)
            direct_selector = joblib.load(selector_p)
            self.assertEqual(direct_selector.named_steps["ig"].scores_.shape, (100,))

            # Kiểm tra gọi trực tiếp scaler.transform -> selector_pca.transform (hợp đồng Huy/Đăng)
            direct_batch = direct_selector.transform(loaded_scaler.transform(X_train[:5]))
            self.assertEqual(direct_batch.shape, (5, 16))

            # Kiểm tra suy luận 1 ảnh (vector 1D) và batch 5 ảnh (ma trận 2D)
            one_vec = transform_features(X_train[0], loaded_scaler, loaded_selector)
            batch_vec = transform_features(X_train[:5], loaded_scaler, loaded_selector)
            self.assertEqual(one_vec.shape, (1, 16))
            self.assertEqual(batch_vec.shape, (5, 16))

            probs_one = loaded_rf.predict_proba(one_vec)
            probs_batch = loaded_rf.predict_proba(batch_vec)
            self.assertEqual(probs_one.shape, (1, 6))
            self.assertEqual(probs_batch.shape, (5, 6))
            np.testing.assert_allclose(probs_one.sum(axis=1), np.ones(1), atol=1e-6)
            np.testing.assert_allclose(probs_batch.sum(axis=1), np.ones(5), atol=1e-6)

            # Kiểm tra Top-3 dự đoán hợp lệ
            top3_idx = np.argsort(probs_one[0])[::-1][:3]
            top3_classes = loaded_rf.classes_[top3_idx]
            self.assertEqual(len(top3_classes), 3)

    def test_end_to_end_train_and_save_best_model_quick_mode(self) -> None:
        X_all, y_all = _make_synthetic_bird_features(
            n_classes=6,
            samples_per_class=15,
            n_features=80,
            n_informative=20,
            seed=99,
        )
        # Chia 80/20 có tầng thủ công theo từng lớp
        train_indices, test_indices = [], []
        for cls in range(6):
            cls_idx = np.flatnonzero(y_all == cls)
            train_indices.extend(cls_idx[:12].tolist())
            test_indices.extend(cls_idx[12:].tolist())

        X_train, y_train = X_all[train_indices], y_all[train_indices]
        X_test, y_test = X_all[test_indices], y_all[test_indices]

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            feat_dir = root / "features"
            models_dir = root / "models"
            feat_dir.mkdir(parents=True, exist_ok=True)

            np.save(feat_dir / "X_train.npy", X_train)
            np.save(feat_dir / "y_train.npy", y_train)
            np.save(feat_dir / "X_test.npy", X_test)
            np.save(feat_dir / "y_test.npy", y_test)

            summary = train_and_save_best_model(
                features_dir=feat_dir,
                models_dir=models_dir,
                expected_dim=80,
                cv_splits=3,
                search_mode="quick",
                scoring="macro_f1",
                require_ig_pca=True,
                random_state=42,
                n_jobs=1,
                evaluate_test=True,
                verbose=False,
            )

            # Kiểm tra toàn bộ file đầu ra được sinh ra đầy đủ
            for filename in (
                "scaler.joblib",
                "selector_pca.joblib",
                "rf_model.joblib",
                "rf_cv_results.csv",
                "rf_train_summary.json",
            ):
                self.assertTrue((models_dir / filename).is_file(), f"Thiếu file {filename}")

            cv_df = pd.read_csv(models_dir / "rf_cv_results.csv")
            self.assertIn("stage1_feature_selection", set(cv_df["stage"]))
            self.assertIn("stage2_rf_tuning", set(cv_df["stage"]))

            saved_summary = json.loads((models_dir / "rf_train_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_summary["n_classes"], 6)
            self.assertIsNotNone(saved_summary["best_feature_config"]["ig_k"])
            self.assertIsNotNone(saved_summary["best_feature_config"]["pca_n_components"])
            self.assertIsNotNone(saved_summary["test_sanity_metrics"])
            self.assertGreaterEqual(saved_summary["test_sanity_metrics"]["top3_acc"], summary["test_sanity_metrics"]["top1_acc"])

            # Kiểm tra hàm tính metric độc lập (4 lớp: mẫu cuối sai Top-1 nhưng đúng Top-3)
            y_true_4 = np.array([0, 1, 2, 3])
            y_proba_4 = np.array(
                [
                    [0.9, 0.05, 0.03, 0.02],
                    [0.05, 0.85, 0.05, 0.05],
                    [0.05, 0.05, 0.85, 0.05],
                    [0.5, 0.3, 0.05, 0.15],  # Đứng thứ 3 cho lớp 3 -> sai Top-1, đúng Top-3
                ],
                dtype=np.float32,
            )
            y_pred_4 = np.argmax(y_proba_4, axis=1)
            metrics = compute_classification_metrics(
                y_true=y_true_4,
                y_pred=y_pred_4,
                y_proba=y_proba_4,
                classes=np.array([0, 1, 2, 3]),
            )
            self.assertAlmostEqual(metrics["top1_acc"], 0.75)
            self.assertAlmostEqual(metrics["top3_acc"], 1.0)
            self.assertGreater(metrics["macro_f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
