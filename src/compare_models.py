"""So sánh RF / Decision Tree / k-NN và Ablation Study (phần của Đăng).

Nguyên tắc: chọn siêu tham số bằng Cross-Validation trên Train;
tập Test chỉ dùng để báo cáo kết quả cuối.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import predict_with_proba
from src.features import FEATURE_SLICES
from src.feature_selection import RANDOM_STATE, select_top_k_indices
from src.train import build_rf_classifier, compute_classification_metrics

DT_GRID = [{"max_depth": d, "min_samples_leaf": leaf}
           for d in (20, None) for leaf in (1, 5)]
KNN_GRID = [{"n_neighbors": k, "metric": m}
            for k in (1, 5, 11, 21) for m in ("euclidean", "cosine")]


def build_model(name: str, params: dict):
    if name == "RandomForest":
        return build_rf_classifier(params)
    if name == "DecisionTree":
        return DecisionTreeClassifier(class_weight="balanced",
                                      random_state=RANDOM_STATE, **params)
    if name == "kNN":
        return KNeighborsClassifier(weights="distance", n_jobs=-1, **params)
    raise ValueError(name)


def make_variant(variant, X_tr, X_other, ig_scores, ig_k, pca_dim):
    """Tạo dữ liệu cho 1 cách giảm chiều; mọi thứ chỉ học từ X_tr."""
    if variant == "all":
        return X_tr, X_other
    if variant == "ig":
        idx = select_top_k_indices(ig_scores, ig_k)
        return X_tr[:, idx], X_other[:, idx]
    if variant == "pca":
        dim = min(pca_dim, X_tr.shape[0] - 1, X_tr.shape[1])
        pca = PCA(n_components=dim, random_state=RANDOM_STATE, svd_solver="randomized")
        return pca.fit_transform(X_tr), pca.transform(X_other)
    raise ValueError(variant)


def evaluate(model, X_tr, y_tr, X_eval, y_eval) -> dict:
    model.fit(X_tr, y_tr)
    pred, proba = predict_with_proba(model, X_eval)
    return compute_classification_metrics(y_eval, pred, proba, model.classes_)


def cross_validate(name, grid, variant, folds, ig_k, pca_dim):
    """Trả về (tham số tốt nhất theo macro F1, điểm CV của tham số đó)."""
    data = [make_variant(variant, f["X_tr_scaled"], f["X_val_scaled"],
                         f["ig_scores"], ig_k, pca_dim) for f in folds]
    best = None
    for params in grid:
        t0 = time.perf_counter()
        scores = [evaluate(build_model(name, params), Xa, f["y_tr"], Xb, f["y_val"])
                  for (Xa, Xb), f in zip(data, folds)]
        mean = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
        print(f"    {name} [{variant}] {params} -> CV macro F1={mean['macro_f1']:.4f}"
              f" ({time.perf_counter() - t0:.0f}s)", flush=True)
        if best is None or mean["macro_f1"] > best[1]["macro_f1"]:
            best = (params, mean)
    return best


def ablation(X_tr, y_tr, X_te, y_te, rf_params) -> list[dict]:
    """Huấn luyện RF riêng trên từng khối đặc trưng (không lọc IG để công bằng)."""
    groups = {name.upper(): sl for name, sl in FEATURE_SLICES.items()}
    groups["HSV+HOG+LBP"] = slice(None)
    rows = []
    for name, sl in groups.items():
        m = evaluate(build_model("RandomForest", rf_params), X_tr[:, sl], y_tr,
                     X_te[:, sl], y_te)
        print(f"    Ablation {name}: {m}", flush=True)
        rows.append({"nhom": name, "so_chieu": X_tr[:, sl].shape[1], "test_top1": m["top1_acc"],
                     "test_top3": m["top3_acc"], "test_macro_f1": m["macro_f1"]})
    return rows
