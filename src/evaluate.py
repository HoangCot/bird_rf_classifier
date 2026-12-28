"""Đánh giá mô hình và phân tích lỗi (phần của Đăng)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # vẽ ra file, không cần cửa sổ
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src.features import FEATURE_SLICES


def predict_with_proba(model, X):
    """Trả về (nhãn đoán, ma trận xác suất)."""
    proba = model.predict_proba(X)
    return model.classes_[np.argmax(proba, axis=1)], proba


def confused_pairs(y_true, y_pred, names, top_n=20) -> pd.DataFrame:
    """Các cặp (loài thật -> loài đoán nhầm) nhiều nhất."""
    labels = np.arange(len(names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum(axis=1)
    rows = []
    for i, j in zip(*np.nonzero(cm)):
        if i != j:
            rows.append({"loai_that": names[i], "bi_doan_thanh": names[j],
                         "so_anh_nham": int(cm[i, j]), "tong_anh_test": int(total[i]),
                         "ti_le_nham": round(float(cm[i, j] / total[i]), 3)})
    df = pd.DataFrame(rows)
    return df.sort_values(["so_anh_nham", "ti_le_nham"], ascending=False).head(top_n)


def per_class_f1(y_true, y_pred, names) -> pd.DataFrame:
    labels = np.arange(len(names))
    scores = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return pd.DataFrame({"class_id": labels, "loai": names, "f1": scores}).sort_values("f1")


def same_group_error_rate(y_true, y_pred, names) -> float:
    """Tỷ lệ lỗi mà loài đoán nhầm cùng 'nhóm' (chữ cuối của tên, vd. Sparrow, Gull)."""
    wrong = [(t, p) for t, p in zip(y_true, y_pred) if t != p]
    if not wrong:
        return 0.0
    return float(np.mean([names[t].split()[-1] == names[p].split()[-1] for t, p in wrong]))


def plot_confusion_matrix(y_true, y_pred, n_classes, path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes)).astype(float)
    cm /= np.maximum(cm.sum(axis=1, keepdims=True), 1)  # chuẩn hóa theo hàng
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.set(title="Confusion Matrix (chuẩn hóa theo loài thật)",
           xlabel="Loài dự đoán (class_id)", ylabel="Loài thật (class_id)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def feature_importance(rf, selected_idx, fig_path: Path) -> pd.DataFrame:
    """Gộp độ quan trọng của RF theo 3 khối HSV / HOG / LBP."""
    full = np.zeros(max(s.stop for s in FEATURE_SLICES.values()))
    full[selected_idx] = rf.feature_importances_
    rows = []
    for name, sl in FEATURE_SLICES.items():
        used = int(((selected_idx >= sl.start) & (selected_idx < sl.stop)).sum())
        total = float(full[sl].sum())
        rows.append({"khoi": name.upper(), "so_chieu_dung": used, "tong_importance": total,
                     "trung_binh_moi_chieu": total / used if used else 0.0})
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, title in [(axes[0], "tong_importance", "Tổng importance"),
                           (axes[1], "trung_binh_moi_chieu", "Trung bình mỗi chiều")]:
        ax.bar(df["khoi"], df[col], color="#3b6ea8")
        ax.set_title(title)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return df


def plot_bars(df: pd.DataFrame, label_col: str, path: Path, title: str):
    metrics = ["test_top1", "test_top3", "test_macro_f1"]
    ax = df.set_index(label_col)[metrics].plot.bar(
        figsize=(10, 4.5), rot=20, color=["#1f4e79", "#5b8fc7", "#b4cde8"])
    ax.set(title=title, xlabel="", ylabel="Điểm trên tập Test")
    ax.figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)
