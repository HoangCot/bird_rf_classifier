"""Huấn luyện và tối ưu siêu tham số Random Forest bằng Stratified 5-Fold CV.

Module phụ trách bởi Sáng (Thành viên 3):
- Kết hợp ``StandardScaler`` + ``Information Gain (mutual_info_classif)`` + ``PCA``
  bên trong từng fold của ``StratifiedKFold(n_splits=5)`` để tuyệt đối không gây
  rò rỉ dữ liệu (data leakage).
- Tối ưu hóa thời gian chạy bằng kỹ thuật cache kết quả chuẩn hóa, điểm IG và PCA
  theo từng fold (chỉ tính ``mutual_info_classif`` đúng 1 lần/fold thay vì lặp lại
  theo từng tổ hợp siêu tham số Random Forest).
- Lưu 3 artifact chính thức:
  - ``models/scaler.joblib``
  - ``models/selector_pca.joblib``
  - ``models/rf_model.joblib``
  cùng bảng nhật ký CV ``models/rf_cv_results.csv`` và ``models/rf_train_summary.json``
  phục vụ phần báo cáo tối ưu siêu tham số.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

# Cho phép chạy trực tiếp bằng `python src/train.py` hoặc `python -m src.train`.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import ParameterGrid, ParameterSampler, StratifiedKFold

from src.feature_selection import (
    EXPECTED_FEATURE_DIM,
    FEATURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    _resolve_pca_step,
    build_scaler,
    compute_information_gain,
    fit_transform_features,
    load_feature_arrays,
    save_feature_artifacts,
    select_top_k_indices,
    validate_feature_matrix,
    validate_labels,
)

# Các cấu hình đặc trưng thử nghiệm ở Giai đoạn 1 (so sánh trực tiếp trước/sau IG & PCA)
DEFAULT_FEATURE_CANDIDATES: list[dict[str, Any]] = [
    {"label": "raw_scaled", "ig_k": None, "pca_n_components": None},
    {"label": "ig_1500_only", "ig_k": 1500, "pca_n_components": None},
    {"label": "ig_1100_only", "ig_k": 1100, "pca_n_components": None},
    {"label": "ig_800_only", "ig_k": 800, "pca_n_components": None},
    {"label": "pca_95_only", "ig_k": None, "pca_n_components": 0.95},
    {"label": "ig_1500_pca_95", "ig_k": 1500, "pca_n_components": 0.95},
    {"label": "ig_1200_pca_95", "ig_k": 1200, "pca_n_components": 0.95},
    {"label": "ig_1200_pca_90", "ig_k": 1200, "pca_n_components": 0.90},
    {"label": "ig_1000_pca_256", "ig_k": 1000, "pca_n_components": 256},
]

IG_ONLY_FEATURE_CANDIDATES: list[dict[str, Any]] = [
    {"label": "ig_500_only", "ig_k": 500, "pca_n_components": None},
    {"label": "ig_800_only", "ig_k": 800, "pca_n_components": None},
    {"label": "ig_1100_only", "ig_k": 1100, "pca_n_components": None},
    {"label": "ig_1500_only", "ig_k": 1500, "pca_n_components": None},
]

QUICK_FEATURE_CANDIDATES: list[dict[str, Any]] = [
    {"label": "raw_scaled", "ig_k": None, "pca_n_components": None},
    {"label": "ig_1200_pca_95", "ig_k": 1200, "pca_n_components": 0.95},
    {"label": "ig_1000_pca_90", "ig_k": 1000, "pca_n_components": 0.90},
]

BASELINE_RF_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": None,
    "max_features": "sqrt",
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "class_weight": None,
}

# Không gian tìm kiếm cho Randomized Search (Giai đoạn 2)
RF_RANDOMIZED_SPACE: dict[str, list[Any]] = {
    "n_estimators": [300, 500],
    "max_depth": [None, 30, 40],
    "max_features": ["sqrt", "log2", 0.05],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2],
    "class_weight": [None, "balanced", "balanced_subsample"],
}

# Lưới cô đọng cho Grid Search (48 tổ hợp có chọn lọc, tránh nổ thời gian)
RF_CURATED_GRID: dict[str, list[Any]] = {
    "n_estimators": [300, 500],
    "max_depth": [None, 30],
    "max_features": ["sqrt", "log2", 0.1],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1],
    "class_weight": [None, "balanced_subsample"],
}

QUICK_RF_CANDIDATES: list[dict[str, Any]] = [
    {
        "n_estimators": 50,
        "max_depth": None,
        "max_features": "sqrt",
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "class_weight": None,
    },
    {
        "n_estimators": 80,
        "max_depth": 20,
        "max_features": "sqrt",
        "min_samples_split": 5,
        "min_samples_leaf": 1,
        "class_weight": "balanced_subsample",
    },
    {
        "n_estimators": 80,
        "max_depth": None,
        "max_features": "log2",
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
    },
]

VALID_SCORING_KEYS: dict[str, str] = {
    "macro_f1": "cv_macro_f1_mean",
    "top1_acc": "cv_top1_mean",
    "top3_acc": "cv_top3_mean",
}


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    classes: np.ndarray | None = None,
) -> dict[str, float]:
    """Tính đồng thời Top-1 Accuracy, Top-3 Accuracy và Macro F1-score."""
    top1 = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    if y_proba is not None:
        if classes is None:
            n_classes = int(y_proba.shape[1]) if y_proba.ndim == 2 else 2
            labels = np.arange(n_classes)
        else:
            labels = np.asarray(classes)
            n_classes = int(labels.shape[0])

        if n_classes <= 3:
            top3 = 1.0
        else:
            top3 = float(top_k_accuracy_score(y_true, y_proba, k=3, labels=labels))
    else:
        top3 = float("nan")

    return {
        "top1_acc": top1,
        "top3_acc": top3,
        "macro_f1": macro_f1,
    }


def build_rf_classifier(
    rf_params: dict[str, Any] | None = None,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """Khởi tạo RandomForestClassifier với bộ siêu tham số hợp lệ."""
    params = dict(BASELINE_RF_PARAMS)
    if rf_params:
        params.update(rf_params)
    return RandomForestClassifier(
        **params,
        random_state=int(random_state),
        n_jobs=int(n_jobs),
    )


def prepare_cv_folds(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 5,
    mi_neighbors: int = 3,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Chuẩn bị các fold Stratified K-Fold với StandardScaler và điểm IG tính riêng từng fold.

    Mỗi fold chỉ ``fit`` StandardScaler và ``mutual_info_classif`` trên phần
    training của chính fold đó (4/5 tập Train) để chống rò rỉ dữ liệu sang validation fold.
    """
    X_tr = validate_feature_matrix(X_train, name="X_train")
    y_tr = validate_labels(y_train, n_samples=X_tr.shape[0], name="y_train")

    _, counts = np.unique(y_tr, return_counts=True)
    min_class_count = int(counts.min())
    if min_class_count < n_splits:
        raise ValueError(
            f"Lớp ít mẫu nhất chỉ có {min_class_count} mẫu, nhỏ hơn n_splits={n_splits}."
        )

    skf = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(random_state))
    folds: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_tr, y_tr)):
        t0 = time.perf_counter()
        scaler = build_scaler()
        X_fold_tr_scaled = scaler.fit_transform(X_tr[tr_idx]).astype(np.float32, copy=False)
        X_fold_val_scaled = scaler.transform(X_tr[val_idx]).astype(np.float32, copy=False)
        y_fold_tr = y_tr[tr_idx]
        y_fold_val = y_tr[val_idx]

        ig_scores = compute_information_gain(
            X_fold_tr_scaled,
            y_fold_tr,
            n_neighbors=mi_neighbors,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        elapsed = time.perf_counter() - t0
        if verbose:
            print(
                f"[CV Setup] Fold {fold_idx + 1}/{n_splits}: "
                f"train={len(tr_idx)}, val={len(val_idx)}, "
                f"StandardScaler + IG xong trong {elapsed:.2f}s"
            )

        folds.append(
            {
                "fold_idx": fold_idx,
                "X_tr_scaled": X_fold_tr_scaled,
                "y_tr": y_fold_tr,
                "X_val_scaled": X_fold_val_scaled,
                "y_val": y_fold_val,
                "ig_scores": ig_scores,
            }
        )

    return folds


def get_fold_transformed_features(
    fold_data: dict[str, Any],
    ig_k: int | None,
    pca_n_components: int | float | None,
    cache: dict[tuple[int, int | None, str, int | float | None], dict[str, Any]] | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Áp dụng IG + PCA trên từng fold (có cache để không tính lại khi dò RF)."""
    key = (int(fold_data["fold_idx"]), ig_k, type(pca_n_components).__name__, pca_n_components)
    if cache is not None and key in cache:
        return cache[key]

    X_tr_scaled: np.ndarray = fold_data["X_tr_scaled"]
    X_val_scaled: np.ndarray = fold_data["X_val_scaled"]
    ig_scores: np.ndarray = fold_data["ig_scores"]

    selected_idx = select_top_k_indices(ig_scores, ig_k)
    X_tr_ig = X_tr_scaled[:, selected_idx]
    X_val_ig = X_val_scaled[:, selected_idx]
    n_after_ig = int(X_tr_ig.shape[1])

    pca_step = _resolve_pca_step(
        pca_n_components=pca_n_components,
        n_samples=X_tr_ig.shape[0],
        n_features_after_ig=n_after_ig,
        random_state=random_state,
    )

    if pca_step == "passthrough":
        X_tr_out = X_tr_ig
        X_val_out = X_val_ig
        cum_var = float("nan")
    else:
        X_tr_out = np.asarray(pca_step.fit_transform(X_tr_ig), dtype=np.float32)
        X_val_out = np.asarray(pca_step.transform(X_val_ig), dtype=np.float32)
        cum_var = float(np.sum(pca_step.explained_variance_ratio_))

    payload = {
        "X_tr": X_tr_out,
        "X_val": X_val_out,
        "n_features_after_ig": n_after_ig,
        "n_features_out": int(X_tr_out.shape[1]),
        "pca_cum_var": cum_var,
    }
    if cache is not None:
        cache[key] = payload
    return payload


def evaluate_rf_cv(
    prepared_folds: list[dict[str, Any]],
    ig_k: int | None,
    pca_n_components: int | float | None,
    rf_params: dict[str, Any],
    fold_feature_cache: dict[tuple[int, int | None, str, int | float | None], dict[str, Any]] | None = None,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    stage: str = "cv",
    label: str = "",
) -> dict[str, Any]:
    """Đánh giá một cấu hình (IG, PCA, RandomForest) trên toàn bộ các fold CV."""
    t0 = time.perf_counter()
    top1_list: list[float] = []
    top3_list: list[float] = []
    f1_list: list[float] = []
    n_after_ig_list: list[int] = []
    n_out_list: list[int] = []
    cum_var_list: list[float] = []

    for fold in prepared_folds:
        feats = get_fold_transformed_features(
            fold_data=fold,
            ig_k=ig_k,
            pca_n_components=pca_n_components,
            cache=fold_feature_cache,
            random_state=random_state,
        )
        clf = build_rf_classifier(
            rf_params=rf_params,
            random_state=random_state + int(fold["fold_idx"]),
            n_jobs=n_jobs,
        )
        clf.fit(feats["X_tr"], fold["y_tr"])

        y_proba = clf.predict_proba(feats["X_val"])
        y_pred = clf.classes_[np.argmax(y_proba, axis=1)]
        metrics = compute_classification_metrics(
            y_true=fold["y_val"],
            y_pred=y_pred,
            y_proba=y_proba,
            classes=clf.classes_,
        )

        top1_list.append(metrics["top1_acc"])
        top3_list.append(metrics["top3_acc"])
        f1_list.append(metrics["macro_f1"])
        n_after_ig_list.append(feats["n_features_after_ig"])
        n_out_list.append(feats["n_features_out"])
        if np.isfinite(feats["pca_cum_var"]):
            cum_var_list.append(feats["pca_cum_var"])

    elapsed = time.perf_counter() - t0
    merged_rf = dict(BASELINE_RF_PARAMS)
    merged_rf.update(rf_params)

    return {
        "stage": stage,
        "label": label,
        "ig_k": ig_k,
        "pca_n_components": pca_n_components,
        "n_features_after_ig": int(round(float(np.mean(n_after_ig_list)))),
        "n_features_out_mean": float(np.mean(n_out_list)),
        "pca_cum_var_mean": float(np.mean(cum_var_list)) if cum_var_list else None,
        "n_estimators": merged_rf["n_estimators"],
        "max_depth": merged_rf["max_depth"],
        "max_features": merged_rf["max_features"],
        "min_samples_split": merged_rf["min_samples_split"],
        "min_samples_leaf": merged_rf["min_samples_leaf"],
        "class_weight": merged_rf["class_weight"],
        "cv_top1_mean": float(np.mean(top1_list)),
        "cv_top1_std": float(np.std(top1_list)),
        "cv_top3_mean": float(np.mean(top3_list)),
        "cv_top3_std": float(np.std(top3_list)),
        "cv_macro_f1_mean": float(np.mean(f1_list)),
        "cv_macro_f1_std": float(np.std(f1_list)),
        "fit_time_sec": round(elapsed, 2),
    }


def _rank_key(row: dict[str, Any], primary_col: str) -> tuple[float, float, float]:
    """Khóa sắp xếp ưu tiên metric chính, hòa thì xét Top-1 rồi Top-3."""
    return (
        float(row[primary_col]),
        float(row["cv_top1_mean"]),
        float(row["cv_top3_mean"]),
    )


def generate_rf_candidates(
    search_mode: str = "randomized",
    n_iter: int = 20,
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Sinh danh sách cấu hình siêu tham số Random Forest theo chế độ tìm kiếm."""
    if search_mode == "quick":
        return [dict(c) for c in QUICK_RF_CANDIDATES]

    if search_mode == "grid":
        return [dict(c) for c in ParameterGrid(RF_CURATED_GRID)]

    if search_mode == "randomized":
        # Luôn đưa cấu hình baseline vào đầu để bảo đảm không tệ hơn baseline
        candidates: list[dict[str, Any]] = [dict(BASELINE_RF_PARAMS)]
        seen = {tuple(sorted((k, str(v)) for k, v in BASELINE_RF_PARAMS.items()))}
        sampler = ParameterSampler(
            RF_RANDOMIZED_SPACE,
            n_iter=max(int(n_iter) * 2, 10),
            random_state=int(random_state),
        )
        for sample in sampler:
            sig = tuple(sorted((k, str(v)) for k, v in sample.items()))
            if sig not in seen:
                seen.add(sig)
                candidates.append(dict(sample))
            if len(candidates) >= int(n_iter):
                break
        return candidates

    raise ValueError(
        f"search_mode không hợp lệ: {search_mode!r}. Chọn 'quick', 'randomized' hoặc 'grid'."
    )


def _normalize_feature_candidates(
    candidates: list[dict[str, Any]],
    n_features: int,
) -> list[dict[str, Any]]:
    """Điều chỉnh ig_k vượt quá số chiều (hữu ích khi test trên dữ liệu nhỏ)."""
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[int | None, int | float | None]] = set()
    for item in candidates:
        ig_k = item["ig_k"]
        if ig_k is not None and ig_k >= n_features:
            # Nếu dữ liệu nhỏ hơn mặc định (ví dụ test giả lập), thu tỷ lệ về ~60% số chiều
            ig_k = max(2, int(round(n_features * 0.6)))
        pca_n = item["pca_n_components"]
        sig = (ig_k, pca_n)
        if sig in seen:
            continue
        seen.add(sig)
        normalized.append(
            {
                "label": item.get("label", f"ig_{ig_k}_pca_{pca_n}"),
                "ig_k": ig_k,
                "pca_n_components": pca_n,
            }
        )
    return normalized


def tune_feature_pipeline_and_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: int = 5,
    search_mode: str = "randomized",
    n_iter: int = 20,
    scoring: str = "macro_f1",
    require_ig_pca: bool = True,
    feature_mode: str = "all",
    mi_neighbors: int = 3,
    feature_candidates: list[dict[str, Any]] | None = None,
    rf_candidates: list[dict[str, Any]] | None = None,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    verbose: bool = True,
) -> dict[str, Any]:
    """Chạy quy trình tối ưu 2 giai đoạn trên tập Train bằng Stratified K-Fold CV.

    - Giai đoạn 1: So sánh các phương án (không giảm chiều, chỉ IG, chỉ PCA, IG+PCA).
    - Giai đoạn 2: Dò siêu tham số Random Forest trên cấu hình đặc trưng tốt nhất.
    """
    if scoring not in VALID_SCORING_KEYS:
        raise ValueError(
            f"scoring phải thuộc {list(VALID_SCORING_KEYS.keys())}, nhận {scoring!r}"
        )
    primary_col = VALID_SCORING_KEYS[scoring]

    X_tr = validate_feature_matrix(X_train, name="X_train")
    y_tr = validate_labels(y_train, n_samples=X_tr.shape[0], name="y_train")

    prepared_folds = prepare_cv_folds(
        X_train=X_tr,
        y_train=y_tr,
        n_splits=cv_splits,
        mi_neighbors=mi_neighbors,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    fold_cache: dict[tuple[int, int | None, str, int | float | None], dict[str, Any]] = {}

    # ----- Giai đoạn 1: Chọn cấu hình IG + PCA -----
    if feature_candidates is not None:
        raw_feat_candidates = feature_candidates
    elif search_mode == "quick":
        raw_feat_candidates = QUICK_FEATURE_CANDIDATES
    elif feature_mode == "ig_only":
        raw_feat_candidates = IG_ONLY_FEATURE_CANDIDATES
    elif feature_mode == "ig_pca":
        raw_feat_candidates = [
            c for c in DEFAULT_FEATURE_CANDIDATES
            if c["ig_k"] is not None and c["pca_n_components"] is not None
        ]
    elif feature_mode == "all":
        raw_feat_candidates = DEFAULT_FEATURE_CANDIDATES
    else:
        raise ValueError(
            f"feature_mode không hợp lệ: {feature_mode!r}. Chọn 'all', 'ig_only' hoặc 'ig_pca'."
        )
    feat_candidates = _normalize_feature_candidates(raw_feat_candidates, n_features=X_tr.shape[1])

    stage1_rf = dict(BASELINE_RF_PARAMS)
    if search_mode == "quick":
        stage1_rf["n_estimators"] = 50

    stage1_rows: list[dict[str, Any]] = []
    if verbose:
        print(f"\n=== Giai đoạn 1: Đánh giá {len(feat_candidates)} cấu hình IG / PCA ({cv_splits}-Fold CV) ===")

    for idx, cfg in enumerate(feat_candidates, start=1):
        row = evaluate_rf_cv(
            prepared_folds=prepared_folds,
            ig_k=cfg["ig_k"],
            pca_n_components=cfg["pca_n_components"],
            rf_params=stage1_rf,
            fold_feature_cache=fold_cache,
            random_state=random_state,
            n_jobs=n_jobs,
            stage="stage1_feature_selection",
            label=cfg["label"],
        )
        stage1_rows.append(row)
        if verbose:
            print(
                f"  [{idx}/{len(feat_candidates)}] {cfg['label']:18s} | "
                f"dim={row['n_features_out_mean']:.0f} | "
                f"Top-1={row['cv_top1_mean']:.4f} | Top-3={row['cv_top3_mean']:.4f} | "
                f"Macro-F1={row['cv_macro_f1_mean']:.4f} ({row['fit_time_sec']:.1f}s)"
            )

    eligible_stage1 = [
        r for r in stage1_rows
        if (r["ig_k"] is not None and r["pca_n_components"] is not None)
    ]
    pool_stage1 = eligible_stage1 if (require_ig_pca and eligible_stage1) else stage1_rows
    best_stage1 = max(pool_stage1, key=lambda r: _rank_key(r, primary_col))
    best_ig_k = best_stage1["ig_k"]
    best_pca_n = best_stage1["pca_n_components"]

    if verbose:
        print(
            f"--> Chọn cấu hình đặc trưng tốt nhất: {best_stage1['label']} "
            f"(ig_k={best_ig_k}, pca={best_pca_n}, {scoring}={best_stage1[primary_col]:.4f})"
        )

    # ----- Giai đoạn 2: Dò siêu tham số Random Forest -----
    rf_list = (
        rf_candidates
        if rf_candidates is not None
        else generate_rf_candidates(
            search_mode=search_mode,
            n_iter=n_iter,
            random_state=random_state,
        )
    )

    stage2_rows: list[dict[str, Any]] = []
    if verbose:
        print(f"\n=== Giai đoạn 2: Dò {len(rf_list)} cấu hình Random Forest ({cv_splits}-Fold CV) ===")

    for idx, rf_cfg in enumerate(rf_list, start=1):
        row = evaluate_rf_cv(
            prepared_folds=prepared_folds,
            ig_k=best_ig_k,
            pca_n_components=best_pca_n,
            rf_params=rf_cfg,
            fold_feature_cache=fold_cache,
            random_state=random_state,
            n_jobs=n_jobs,
            stage="stage2_rf_tuning",
            label=f"rf_cfg_{idx:02d}",
        )
        stage2_rows.append(row)
        if verbose:
            print(
                f"  [{idx}/{len(rf_list)}] trees={row['n_estimators']}, depth={row['max_depth']}, "
                f"feat={row['max_features']}, split={row['min_samples_split']}, "
                f"leaf={row['min_samples_leaf']}, cw={row['class_weight']} | "
                f"Top-1={row['cv_top1_mean']:.4f} | Top-3={row['cv_top3_mean']:.4f} | "
                f"Macro-F1={row['cv_macro_f1_mean']:.4f} ({row['fit_time_sec']:.1f}s)"
            )

    best_stage2 = max(stage2_rows, key=lambda r: _rank_key(r, primary_col))
    best_rf_params = {
        "n_estimators": best_stage2["n_estimators"],
        "max_depth": best_stage2["max_depth"],
        "max_features": best_stage2["max_features"],
        "min_samples_split": best_stage2["min_samples_split"],
        "min_samples_leaf": best_stage2["min_samples_leaf"],
        "class_weight": best_stage2["class_weight"],
    }

    if verbose:
        print(
            f"--> Cấu hình RF tốt nhất: {best_rf_params} | "
            f"CV Top-1={best_stage2['cv_top1_mean']:.4f}, "
            f"CV Top-3={best_stage2['cv_top3_mean']:.4f}, "
            f"CV Macro-F1={best_stage2['cv_macro_f1_mean']:.4f}"
        )

    cv_results_df = pd.DataFrame(stage1_rows + stage2_rows)
    return {
        "best_ig_k": best_ig_k,
        "best_pca_n_components": best_pca_n,
        "best_rf_params": best_rf_params,
        "best_stage1_row": best_stage1,
        "best_stage2_row": best_stage2,
        "cv_results_df": cv_results_df,
    }


def save_rf_model(
    model: RandomForestClassifier,
    models_dir: str | Path | None = None,
    compress: int = 3,
) -> Path:
    """Lưu mô hình Random Forest tốt nhất ra ``models/rf_model.joblib``."""
    out_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "rf_model.joblib"
    joblib.dump(model, model_path, compress=compress)
    return model_path


def _json_default(obj: Any) -> Any:
    """Chuyển đổi các kiểu NumPy/Path sang kiểu JSON chuẩn."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Không thể tuần tự hóa kiểu {type(obj).__name__} sang JSON")


def load_rf_model(models_dir: str | Path | None = None) -> RandomForestClassifier:
    """Nạp ``models/rf_model.joblib``."""
    base_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    model_path = base_dir / "rf_model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy mô hình Random Forest tại: {model_path}")
    return joblib.load(model_path)


def train_and_save_best_model(
    features_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
    expected_dim: int | None = EXPECTED_FEATURE_DIM,
    cv_splits: int = 5,
    search_mode: str = "randomized",
    n_iter: int = 20,
    scoring: str = "macro_f1",
    require_ig_pca: bool = True,
    feature_mode: str = "all",
    mi_neighbors: int = 3,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    evaluate_test: bool = True,
    compress: int = 3,
    verbose: bool = True,
) -> dict[str, Any]:
    """Chạy toàn bộ pipeline của Sáng: nạp Train -> 5-Fold CV -> fit cuối -> lưu .joblib."""
    t_total = time.perf_counter()
    data = load_feature_arrays(
        features_dir=features_dir,
        load_test=evaluate_test,
        expected_dim=expected_dim,
    )
    X_train = data["X_train"]
    y_train = data["y_train"]

    tuning = tune_feature_pipeline_and_rf(
        X_train=X_train,
        y_train=y_train,
        cv_splits=cv_splits,
        search_mode=search_mode,
        n_iter=n_iter,
        scoring=scoring,
        require_ig_pca=require_ig_pca,
        feature_mode=feature_mode,
        mi_neighbors=mi_neighbors,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    if verbose:
        print("\n=== Huấn luyện cuối cùng trên toàn bộ tập Train ===")

    t_fit = time.perf_counter()
    fitted = fit_transform_features(
        X_train=X_train,
        y_train=y_train,
        X_test=data.get("X_test"),
        ig_k=tuning["best_ig_k"],
        pca_n_components=tuning["best_pca_n_components"],
        mi_neighbors=mi_neighbors,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    best_rf = build_rf_classifier(
        rf_params=tuning["best_rf_params"],
        random_state=random_state,
        n_jobs=n_jobs,
    )
    best_rf.fit(fitted["X_train_transformed"], y_train)
    final_fit_sec = round(time.perf_counter() - t_fit, 2)

    out_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler_path, selector_path = save_feature_artifacts(
        scaler=fitted["scaler"],
        selector_pca=fitted["selector_pca"],
        models_dir=out_dir,
        compress=compress,
    )
    rf_path = save_rf_model(best_rf, models_dir=out_dir, compress=compress)

    cv_csv_path = out_dir / "rf_cv_results.csv"
    tuning["cv_results_df"].to_csv(cv_csv_path, index=False, encoding="utf-8-sig")

    # Đánh giá nhanh trên tập Test (chỉ đọc báo cáo, KHÔNG tham gia chọn mô hình)
    test_metrics: dict[str, float] | None = None
    if evaluate_test and "X_test_transformed" in fitted and "y_test" in data:
        y_test_proba = best_rf.predict_proba(fitted["X_test_transformed"])
        y_test_pred = best_rf.classes_[np.argmax(y_test_proba, axis=1)]
        test_metrics = compute_classification_metrics(
            y_true=data["y_test"],
            y_pred=y_test_pred,
            y_proba=y_test_proba,
            classes=best_rf.classes_,
        )

    summary: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "random_state": int(random_state),
        "cv_splits": int(cv_splits),
        "search_mode": search_mode,
        "scoring": scoring,
        "require_ig_pca": bool(require_ig_pca),
        "n_train_samples": int(X_train.shape[0]),
        "n_classes": int(len(best_rf.classes_)),
        "feature_dimensions": {
            "input": int(fitted["n_features_in"]),
            "after_ig": int(fitted["n_features_after_ig"]),
            "after_pca": int(fitted["n_features_out"]),
            "pca_cumulative_variance": fitted["cumulative_variance"],
        },
        "best_feature_config": {
            "ig_k": tuning["best_ig_k"],
            "pca_n_components": tuning["best_pca_n_components"],
        },
        "best_rf_params": tuning["best_rf_params"],
        "best_cv_metrics": {
            "top1_acc_mean": tuning["best_stage2_row"]["cv_top1_mean"],
            "top1_acc_std": tuning["best_stage2_row"]["cv_top1_std"],
            "top3_acc_mean": tuning["best_stage2_row"]["cv_top3_mean"],
            "top3_acc_std": tuning["best_stage2_row"]["cv_top3_std"],
            "macro_f1_mean": tuning["best_stage2_row"]["cv_macro_f1_mean"],
            "macro_f1_std": tuning["best_stage2_row"]["cv_macro_f1_std"],
        },
        "test_sanity_metrics": test_metrics,
        "timing_sec": {
            "final_fit": final_fit_sec,
            "total": round(time.perf_counter() - t_total, 2),
        },
        "artifacts": {
            "scaler": str(scaler_path),
            "selector_pca": str(selector_path),
            "rf_model": str(rf_path),
            "cv_results_csv": str(cv_csv_path),
        },
    }

    summary_path = out_dir / "rf_train_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=_json_default)

    if verbose:
        print(
            f"Giảm chiều cuối cùng: {fitted['n_features_in']} -> "
            f"IG({fitted['n_features_after_ig']}) -> PCA({fitted['n_features_out']})"
        )
        if fitted["cumulative_variance"] is not None:
            print(f"Tổng phương sai PCA giữ lại: {fitted['cumulative_variance'] * 100:.2f}%")
        if test_metrics is not None:
            print(
                f"[Test Sanity Check] Top-1={test_metrics['top1_acc']:.4f} | "
                f"Top-3={test_metrics['top3_acc']:.4f} | "
                f"Macro-F1={test_metrics['macro_f1']:.4f}"
            )
        print(f"Đã lưu artifacts tại: {out_dir}")
        print(f"  - {scaler_path.name}")
        print(f"  - {selector_path.name}")
        print(f"  - {rf_path.name}")
        print(f"  - {cv_csv_path.name}")
        print(f"  - {summary_path.name}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện & tối ưu Random Forest bằng Stratified 5-Fold CV."
    )
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument(
        "--search-mode",
        choices=["quick", "randomized", "grid"],
        default="randomized",
        help="Chiến lược dò siêu tham số Random Forest (mặc định: randomized).",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=20,
        help="Số cấu hình RF thử trong chế độ randomized.",
    )
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument(
        "--scoring",
        choices=list(VALID_SCORING_KEYS.keys()),
        default="macro_f1",
        help="Chỉ số chính để chọn mô hình tốt nhất trên CV.",
    )
    parser.add_argument("--mi-neighbors", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--feature-mode",
        choices=["all", "ig_only", "ig_pca"],
        default="all",
        help="Nhóm cấu hình đặc trưng đánh giá ở Giai đoạn 1 (mặc định: all).",
    )
    parser.add_argument(
        "--allow-no-reduction",
        action="store_true",
        help="Cho phép Giai đoạn 1 chọn phương án không dùng IG hoặc không dùng PCA.",
    )
    parser.add_argument(
        "--skip-test-eval",
        action="store_true",
        help="Bỏ qua bước kiểm tra nhanh trên X_test.npy sau khi lưu mô hình.",
    )
    args = parser.parse_args()

    train_and_save_best_model(
        features_dir=args.features_dir,
        models_dir=args.models_dir,
        cv_splits=args.cv_splits,
        search_mode=args.search_mode,
        n_iter=args.n_iter,
        scoring=args.scoring,
        require_ig_pca=not args.allow_no_reduction,
        feature_mode=args.feature_mode,
        mi_neighbors=args.mi_neighbors,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        evaluate_test=not args.skip_test_eval,
        verbose=True,
    )


if __name__ == "__main__":
    main()
