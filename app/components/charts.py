"""Thư viện biểu đồ Plotly tương tác cho ứng dụng Web Streamlit.

Bao gồm:
- Biểu đồ dự đoán Top-K (Top-3) loài chim hỗ trợ 2 chế độ: Xác suất đã hiệu chuẩn
  (OOB Temperature Scaling) và Phiếu bầu thô 500 cây Random Forest.
- Biểu đồ Reliability Diagram kiểm chứng hiệu chuẩn xác suất (Trước vs Sau).
- Biểu đồ EDA bộ dữ liệu CUB-200-2011 (phân bố ảnh/loài, trạng thái tiền xử lý).
- Biểu đồ chọn lọc đặc trưng Information Gain & phân bố theo 3 khối HSV/HOG/LBP.
- Biểu đồ Stratified 5-Fold CV (Giai đoạn 1 & Giai đoạn 2) và Feature Importance.
- Biểu đồ đối chứng mô hình (RF vs DT vs k-NN), Ablation Study và phân tích lỗi.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.features import FEATURE_SLICES, HOG_DIM, HSV_DIM, LBP_DIM
from src.predict import PredictionItem

# Bảng màu nhất quán lấy cảm hứng từ thiên nhiên & học thuật
COLOR_PRIMARY = "#0F766E"
COLOR_TEAL = "#14B8A6"
COLOR_TEAL_LIGHT = "#5EEAD4"
COLOR_AMBER = "#D97706"
COLOR_CORAL = "#E11D48"
COLOR_INDIGO = "#4F46E5"
COLOR_SLATE = "#475569"
COLOR_SLATE_LIGHT = "#94A3B8"

BLOCK_COLORS = {
    "HSV": "#0F766E",
    "HOG": "#2563EB",
    "LBP": "#D97706",
}

_BASE_LAYOUT = dict(
    font=dict(family="Be Vietnam Pro, Segoe UI, sans-serif", color="#0F172A", size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    margin=dict(l=16, r=28, t=46, b=28),
)


def _apply_clean_style(
    fig: go.Figure,
    title: str = "",
    height: int = 360,
    *,
    top_legend: bool = False,
) -> go.Figure:
    layout = dict(_BASE_LAYOUT)
    if top_legend:
        layout["margin"] = dict(l=16, r=28, t=88, b=32)
        layout["legend"] = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
        )
        title_cfg = dict(
            text=title,
            font=dict(size=14, color="#0F172A"),
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
        )
    else:
        title_cfg = dict(text=title, font=dict(size=14, color="#0F172A"), x=0.0, xanchor="left")

    fig.update_layout(**layout, title=title_cfg, height=height)
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def plot_top_k_predictions(
    predictions: Sequence[PredictionItem],
    *,
    mode: str = "calibrated",
) -> go.Figure:
    """Biểu đồ thanh ngang xác suất Top-K (mặc định Top-3) loài chim dự đoán.

    Tham số ``mode``:
    - ``"calibrated"`` (mặc định): Xác suất đã hiệu chuẩn OOB Temperature Scaling.
    - ``"raw"``: Tỷ lệ phiếu bầu mềm thô của 500 cây Random Forest trên 200 lớp.
    """
    if not predictions:
        return _apply_clean_style(go.Figure(), "Chưa có dữ liệu dự đoán", height=250)

    use_calibrated = mode != "raw"
    ordered = list(reversed(predictions))
    labels = [f"#{p.rank} · {p.species_name}" for p in ordered]

    if use_calibrated:
        vals_pct = [
            (p.calibrated_probability if p.calibrated_probability > 0 else p.probability) * 100.0
            for p in ordered
        ]
        chart_title = f"Xác suất hậu nghiệm đã hiệu chuẩn — Top-{len(predictions)} loài dự đoán"
        x_title = "Xác suất đã hiệu chuẩn (%)"
    else:
        vals_pct = [p.probability * 100.0 for p in ordered]
        chart_title = f"Tỷ lệ phiếu bầu thô 500 cây Random Forest — Top-{len(predictions)} loài (trên 200 lớp)"
        x_title = "Tỷ lệ phiếu bầu thô RF (%)"

    colors = []
    for p in ordered:
        if p.rank == 1:
            colors.append(COLOR_PRIMARY)
        elif p.rank == 2:
            colors.append(COLOR_TEAL)
        else:
            colors.append("#94A3B8")

    custom = np.column_stack(
        [
            [p.class_id for p in ordered],
            [p.species_name for p in ordered],
            [p.calibrated_probability * 100.0 for p in ordered],
            [p.probability * 100.0 for p in ordered],
            [p.top_k_share * 100.0 for p in ordered],
            [p.lift_vs_random for p in ordered],
        ]
    )

    max_pct = max(vals_pct) if vals_pct else 10.0
    x_upper = min(100.0, max(max_pct * 1.32, 12.0))

    fig = go.Figure(
        go.Bar(
            x=vals_pct,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.2f}%" for v in vals_pct],
            textposition="outside",
            textfont=dict(size=12.5, color="#0F172A"),
            customdata=custom,
            hovertemplate=(
                "<b>%{customdata[1]}</b> (mã lớp %{customdata[0]})<br>"
                "Xác suất hiệu chuẩn: <b>%{customdata[2]:.2f}%</b><br>"
                "Phiếu bầu thô 500 cây RF: %{customdata[3]:.2f}% (gấp %{customdata[5]:.1f}× nền ngẫu nhiên)<br>"
                "Tỷ trọng trong Top-K: %{customdata[4]:.1f}%<extra></extra>"
            ),
        )
    )
    _apply_clean_style(fig, title=chart_title, height=255 + 28 * max(0, len(predictions) - 3))
    fig.update_xaxes(range=[0, x_upper], title=x_title, ticksuffix="%")
    fig.update_yaxes(automargin=True)
    return fig


def plot_reliability_diagram(
    raw_bins: pd.DataFrame,
    cal_bins: pd.DataFrame,
    *,
    ece_raw: float,
    ece_cal: float,
    temperature: float,
) -> go.Figure:
    """Biểu đồ Reliability Diagram đối chiếu độ hiệu chuẩn xác suất trước & sau Temperature Scaling."""
    fig = go.Figure()

    # Đường chuẩn lý tưởng y = x (xác suất dự đoán khớp tuyệt đối độ chính xác thực tế)
    fig.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, 100],
            mode="lines",
            name="Hiệu chuẩn lý tưởng (y = x)",
            line=dict(color="#94A3B8", width=2, dash="dot"),
            hoverinfo="skip",
        )
    )

    if not raw_bins.empty:
        fig.add_trace(
            go.Scatter(
                x=raw_bins["mean_conf"] * 100.0,
                y=raw_bins["empirical_acc"] * 100.0,
                mode="lines+markers",
                name=f"Phiếu bầu thô RF (ECE = {ece_raw * 100:.2f}%)",
                line=dict(color=COLOR_AMBER, width=2.4, dash="dash"),
                marker=dict(size=9, symbol="circle"),
                customdata=raw_bins["count"],
                hovertemplate=(
                    "<b>Phiếu bầu thô RF</b><br>"
                    "Xác suất trung bình: %{x:.1f}%<br>"
                    "Độ chính xác thực tế: <b>%{y:.1f}%</b><br>"
                    "Số ảnh trong khoảng: %{customdata}<extra></extra>"
                ),
            )
        )

    if not cal_bins.empty:
        fig.add_trace(
            go.Scatter(
                x=cal_bins["mean_conf"] * 100.0,
                y=cal_bins["empirical_acc"] * 100.0,
                mode="lines+markers",
                name=f"Sau hiệu chuẩn OOB T={temperature:.3f} (ECE = {ece_cal * 100:.2f}%)",
                line=dict(color=COLOR_PRIMARY, width=3.0),
                marker=dict(size=10, symbol="diamond"),
                customdata=cal_bins["count"],
                hovertemplate=(
                    "<b>Sau hiệu chuẩn OOB</b><br>"
                    "Xác suất trung bình: %{x:.1f}%<br>"
                    "Độ chính xác thực tế: <b>%{y:.1f}%</b><br>"
                    "Số ảnh trong khoảng: %{customdata}<extra></extra>"
                ),
            )
        )

    _apply_clean_style(
        fig,
        title="Biểu đồ kiểm chứng hiệu chuẩn xác suất (Reliability Diagram trên 2,358 ảnh Test)",
        height=420,
        top_legend=True,
    )
    fig.update_xaxes(title="Xác suất dự đoán trung bình (%)", range=[0, 100], ticksuffix="%")
    fig.update_yaxes(
        title="Độ chính xác thực tế (%)",
        range=[0, 100],
        ticksuffix="%",
        showgrid=True,
        gridcolor="#F1F5F9",
    )
    return fig


def plot_class_distribution(splits_df: pd.DataFrame) -> go.Figure:
    """Biểu đồ phân bố số lượng ảnh trên 200 loài chim (CUB-200-2011)."""
    counts = (
        splits_df.groupby(["class_id", "class_name"], as_index=False)
        .size()
        .rename(columns={"size": "num_images"})
        .sort_values("num_images", ascending=True)
    )
    bins = counts["num_images"].value_counts().sort_index()
    colors = [COLOR_AMBER if n < 55 else COLOR_PRIMARY for n in bins.index]

    fig = go.Figure(
        go.Bar(
            x=bins.index.astype(str),
            y=bins.values,
            marker_color=colors,
            text=bins.values,
            textposition="outside",
            hovertemplate="Số ảnh/loài: <b>%{x}</b><br>Số loài: <b>%{y}</b><extra></extra>",
        )
    )
    _apply_clean_style(
        fig,
        title="Phân bố số lượng ảnh trên 200 loài (cam: 14 loài dưới 55 ảnh)",
        height=360,
    )
    fig.update_xaxes(title="Số lượng ảnh của mỗi loài")
    fig.update_yaxes(title="Số lượng loài chim", showgrid=True, gridcolor="#F1F5F9")
    return fig


def plot_preprocessing_status(status_counts: dict[str, int]) -> go.Figure:
    """Biểu đồ tỷ lệ trạng thái tách nền GrabCut trên toàn bộ 11,787 ảnh."""
    label_vn = {
        "grabcut_ok": "GrabCut thành công",
        "fallback_empty_mask": "Fallback (mask rỗng)",
        "fallback_full_frame": "Fallback (toàn khung)",
        "fallback_grabcut_error": "Fallback (lỗi GrabCut)",
    }
    color_map = {
        "grabcut_ok": COLOR_PRIMARY,
        "fallback_empty_mask": COLOR_AMBER,
        "fallback_full_frame": COLOR_INDIGO,
        "fallback_grabcut_error": COLOR_CORAL,
    }
    keys = [k for k, v in status_counts.items() if v > 0]
    labels = [label_vn.get(k, k) for k in keys]
    values = [status_counts[k] for k in keys]
    colors = [color_map.get(k, COLOR_SLATE) for k in keys]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.52,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
            textinfo="percent+value",
            hovertemplate="<b>%{label}</b><br>Số ảnh: %{value:,} (%{percent})<extra></extra>",
        )
    )
    _apply_clean_style(fig, title="Tỷ lệ trạng thái tách nền GrabCut (11,787 ảnh)", height=340)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.15, x=0.0))
    return fig


def plot_feature_block_breakdown(selected_mask: np.ndarray | None = None) -> go.Figure:
    """So sánh số chiều 3 khối HSV / HOG / LBP trước và sau chọn lọc Information Gain."""
    blocks = ["HSV", "HOG", "LBP"]
    orig_dims = [HSV_DIM, HOG_DIM, LBP_DIM]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Ban đầu (2,316 chiều)",
            x=blocks,
            y=orig_dims,
            marker_color="#CBD5E1",
            text=[f"{d:,}" for d in orig_dims],
            textposition="outside",
        )
    )

    if selected_mask is not None and len(selected_mask) == HSV_DIM + HOG_DIM + LBP_DIM:
        kept_dims = [
            int(selected_mask[FEATURE_SLICES["hsv"]].sum()),
            int(selected_mask[FEATURE_SLICES["hog"]].sum()),
            int(selected_mask[FEATURE_SLICES["lbp"]].sum()),
        ]
        kept_pcts = [k / o * 100.0 for k, o in zip(kept_dims, orig_dims)]
        fig.add_trace(
            go.Bar(
                name=f"Giữ lại sau IG ({sum(kept_dims):,} chiều)",
                x=blocks,
                y=kept_dims,
                marker_color=[BLOCK_COLORS[b] for b in blocks],
                text=[f"{k:,} ({p:.1f}%)" for k, p in zip(kept_dims, kept_pcts)],
                textposition="outside",
            )
        )

    _apply_clean_style(
        fig,
        title="Số chiều đặc trưng theo từng khối trước & sau Information Gain",
        height=395,
        top_legend=True,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Số chiều đặc trưng", showgrid=True, gridcolor="#F1F5F9")
    return fig


def plot_ig_distribution_by_block(
    ig_scores: np.ndarray,
    selected_mask: np.ndarray,
) -> go.Figure:
    """Phân bố điểm Information Gain trên 3 khối đặc trưng HSV, HOG, LBP."""
    fig = go.Figure()
    for name, sl in [("HSV", FEATURE_SLICES["hsv"]), ("HOG", FEATURE_SLICES["hog"]), ("LBP", FEATURE_SLICES["lbp"])]:
        vals = np.asarray(ig_scores[sl], dtype=np.float64)
        fig.add_trace(
            go.Box(
                y=vals,
                name=f"{name} ({len(vals)})",
                marker_color=BLOCK_COLORS[name],
                boxmean=True,
                jitter=0.25,
                pointpos=0.0,
            )
        )

    if selected_mask.any():
        threshold = float(np.min(ig_scores[selected_mask]))
        fig.add_hline(
            y=threshold,
            line_dash="dash",
            line_color=COLOR_CORAL,
            annotation_text=f"Ngưỡng chọn Top-{int(selected_mask.sum())}: IG ≥ {threshold:.4f}",
            annotation_position="top right",
        )

    _apply_clean_style(
        fig,
        title="Phân bố điểm Information Gain (Mutual Information) theo nhóm đặc trưng",
        height=370,
    )
    fig.update_yaxes(title="Điểm Information Gain", showgrid=True, gridcolor="#F1F5F9")
    return fig


def plot_cv_stage1_ig(cv_df: pd.DataFrame) -> go.Figure:
    """Biểu đồ Giai đoạn 1: Ảnh hưởng ngưỡng chọn lọc ig_k trên Stratified 5-Fold CV."""
    stage1 = cv_df[cv_df["stage"] == "stage1_feature_selection"].copy()
    if stage1.empty:
        return _apply_clean_style(go.Figure(), "Chưa có dữ liệu Stage 1 CV", height=320)

    stage1["sort_dim"] = pd.to_numeric(stage1["n_features_out"], errors="coerce").fillna(2316)
    stage1 = stage1.sort_values("sort_dim")
    x_labels = [
        f"{row['label']} ({int(row['n_features_out'])})"
        for _, row in stage1.iterrows()
    ]

    fig = go.Figure()
    metrics = [
        ("cv_top3_mean", "cv_top3_std", "CV Top-3 Accuracy", COLOR_TEAL),
        ("cv_top1_mean", "cv_top1_std", "CV Top-1 Accuracy", COLOR_PRIMARY),
        ("cv_macro_f1_mean", "cv_macro_f1_std", "CV Macro F1-score", COLOR_AMBER),
    ]
    for mean_col, std_col, title_lbl, color in metrics:
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=stage1[mean_col] * 100.0,
                error_y=dict(type="data", array=stage1[std_col] * 100.0, visible=True),
                mode="lines+markers",
                name=title_lbl,
                line=dict(color=color, width=2.5),
                marker=dict(size=8),
                hovertemplate="%{x}<br>" + title_lbl + ": <b>%{y:.2f}%</b><extra></extra>",
            )
        )

    _apply_clean_style(
        fig,
        title="Giai đoạn 1 (5-Fold CV): Hiệu năng theo số chiều Information Gain (ig_k)",
        height=395,
        top_legend=True,
    )
    fig.update_yaxes(title="Điểm số (%)", ticksuffix="%", showgrid=True, gridcolor="#F1F5F9")
    return fig


def plot_cv_stage2_tuning(cv_df: pd.DataFrame) -> go.Figure:
    """Biểu đồ Giai đoạn 2: So sánh các cấu hình siêu tham số Random Forest (5-Fold CV)."""
    stage2 = cv_df[cv_df["stage"] == "stage2_rf_tuning"].copy()
    if stage2.empty:
        return _apply_clean_style(go.Figure(), "Chưa có dữ liệu Stage 2 CV", height=320)

    stage2 = stage2.sort_values("cv_macro_f1_mean", ascending=True)
    best_label = stage2.iloc[-1]["label"]

    def _desc(row: pd.Series) -> str:
        depth = "None" if pd.isna(row["max_depth"]) else str(int(row["max_depth"]))
        cw = "None" if pd.isna(row["class_weight"]) else str(row["class_weight"])
        return (
            f"{row['label']} (T={int(row['n_estimators'])}, "
            f"feat={row['max_features']}, d={depth}, cw={cw})"
        )

    y_labels = [_desc(r) for _, r in stage2.iterrows()]
    colors = [COLOR_PRIMARY if lbl == best_label else "#64748B" for lbl in stage2["label"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="CV Macro F1",
            y=y_labels,
            x=stage2["cv_macro_f1_mean"] * 100.0,
            orientation="h",
            marker_color=colors,
            text=[f"{v * 100:.2f}%" for v in stage2["cv_macro_f1_mean"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>CV Macro F1: <b>%{x:.2f}%</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="CV Top-1 Acc",
            y=y_labels,
            x=stage2["cv_top1_mean"] * 100.0,
            mode="markers",
            marker=dict(color=COLOR_AMBER, size=9, symbol="diamond"),
            hovertemplate="<b>%{y}</b><br>CV Top-1: <b>%{x:.2f}%</b><extra></extra>",
        )
    )

    max_x = float(max(stage2["cv_top1_mean"].max(), stage2["cv_macro_f1_mean"].max()) * 100.0)
    _apply_clean_style(
        fig,
        title="Giai đoạn 2 (5-Fold CV): Xếp hạng 10 cấu hình siêu tham số Random Forest",
        height=450,
        top_legend=True,
    )
    fig.update_xaxes(range=[18, max_x + 3.5], title="Điểm CV (%)", ticksuffix="%")
    fig.update_yaxes(automargin=True)
    return fig


def _feature_name_from_index(orig_idx: int) -> tuple[str, str]:
    """Đổi chỉ số cột gốc (0..2315) thành tên dễ đọc và tên khối đặc trưng."""
    if orig_idx < HSV_DIM:
        h = orig_idx // 64
        rem = orig_idx % 64
        s = rem // 8
        v = rem % 8
        return f"HSV[H{h}-S{s}-V{v}]", "HSV"
    if orig_idx < HSV_DIM + HOG_DIM:
        return f"HOG[#{orig_idx - HSV_DIM}]", "HOG"
    lbp_local = orig_idx - (HSV_DIM + HOG_DIM)
    region = lbp_local // 10
    level = lbp_local % 10
    return f"LBP[ô {region // 2},{region % 2} · mức {level}]", "LBP"


def plot_feature_importance_by_block(rf_model: Any, selector: Any) -> go.Figure:
    """Tỷ trọng tầm quan trọng (Gini Feature Importance) theo 3 nhóm HSV / HOG / LBP."""
    importances = np.asarray(rf_model.feature_importances_, dtype=np.float64)
    if selector is not None and hasattr(selector, "get_support"):
        orig_indices = np.asarray(selector.get_support(indices=True), dtype=np.int64)
    else:
        orig_indices = np.arange(len(importances), dtype=np.int64)

    totals = {"HSV": 0.0, "HOG": 0.0, "LBP": 0.0}
    counts = {"HSV": 0, "HOG": 0, "LBP": 0}
    for orig_idx, imp in zip(orig_indices, importances):
        _, blk = _feature_name_from_index(int(orig_idx))
        totals[blk] += float(imp)
        counts[blk] += 1

    blocks = ["HSV", "HOG", "LBP"]
    pcts = [totals[b] * 100.0 for b in blocks]
    avg_per_dim = [
        (totals[b] / counts[b] * 100.0) if counts[b] > 0 else 0.0 for b in blocks
    ]

    fig = go.Figure(
        go.Bar(
            x=[f"{b}\n({counts[b]} chiều)" for b in blocks],
            y=pcts,
            marker_color=[BLOCK_COLORS[b] for b in blocks],
            text=[f"{p:.1f}%" for p in pcts],
            textposition="outside",
            customdata=np.column_stack([[counts[b] for b in blocks], avg_per_dim]),
            hovertemplate=(
                "<b>Khối %{x}</b><br>"
                "Tổng đóng góp Gini: <b>%{y:.2f}%</b><br>"
                "Trung bình mỗi chiều: %{customdata[1]:.4f}%<extra></extra>"
            ),
        )
    )
    _apply_clean_style(
        fig,
        title="Tổng tỷ trọng Feature Importance (Gini) theo nhóm đặc trưng",
        height=350,
    )
    fig.update_yaxes(
        title="Tỷ trọng đóng góp (%)",
        ticksuffix="%",
        range=[0, max(pcts) * 1.2],
        showgrid=True,
        gridcolor="#F1F5F9",
    )
    return fig


def plot_top_features_importance(
    rf_model: Any,
    selector: Any,
    top_n: int = 20,
) -> go.Figure:
    """Top-N đặc trưng đơn lẻ quan trọng nhất theo Gini Importance của Random Forest."""
    importances = np.asarray(rf_model.feature_importances_, dtype=np.float64)
    if selector is not None and hasattr(selector, "get_support"):
        orig_indices = np.asarray(selector.get_support(indices=True), dtype=np.int64)
    else:
        orig_indices = np.arange(len(importances), dtype=np.int64)

    order = np.argsort(-importances)[:top_n][::-1]
    names: list[str] = []
    blocks: list[str] = []
    vals: list[float] = []
    for pos in order:
        fname, blk = _feature_name_from_index(int(orig_indices[int(pos)]))
        names.append(fname)
        blocks.append(blk)
        vals.append(float(importances[int(pos)]) * 100.0)

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=[BLOCK_COLORS[b] for b in blocks],
            text=[f"{v:.3f}%" for v in vals],
            textposition="outside",
            customdata=blocks,
            hovertemplate="<b>%{y}</b> (%{customdata})<br>Importance: <b>%{x:.4f}%</b><extra></extra>",
        )
    )
    _apply_clean_style(
        fig,
        title=f"Top-{top_n} đặc trưng có Gini Importance cao nhất trong Random Forest",
        height=460,
    )
    fig.update_xaxes(title="Gini Importance (%)", ticksuffix="%", range=[0, max(vals) * 1.22])
    fig.update_yaxes(automargin=True)
    return fig


def _normalize_metrics_records(raw: Any) -> pd.DataFrame:
    """Chuẩn hóa linh hoạt dữ liệu từ ``models/model_metrics.json`` (nhiều schema khác nhau)."""
    rows: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                rows.append(dict(item))
    elif isinstance(raw, dict):
        for key, val in raw.items():
            if isinstance(val, dict):
                entry = dict(val)
                entry.setdefault("name", str(key))
                rows.append(entry)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Hỗ trợ trực tiếp schema tiếng Việt từ models/model_metrics.json của Đăng
    if "name" not in df.columns:
        if "mo_hinh" in df.columns and "dac_trung" in df.columns:
            df["name"] = df["mo_hinh"].astype(str) + " · " + df["dac_trung"].astype(str)
        elif "nhom" in df.columns and "so_chieu" in df.columns:
            df["name"] = [
                f"{n} ({int(d):,})" if pd.notna(d) else str(n)
                for n, d in zip(df["nhom"], df["so_chieu"])
            ]

    rename_candidates = {
        "model": "name",
        "model_name": "name",
        "mo_hinh": "name",
        "nhom": "name",
        "experiment": "name",
        "feature_set": "name",
        "test_top1": "top1_acc",
        "top1": "top1_acc",
        "top1_accuracy": "top1_acc",
        "top_1_accuracy": "top1_acc",
        "accuracy": "top1_acc",
        "cv_top1": "top1_acc",
        "test_top3": "top3_acc",
        "top3": "top3_acc",
        "top3_accuracy": "top3_acc",
        "top_3_accuracy": "top3_acc",
        "cv_top3": "top3_acc",
        "test_macro_f1": "macro_f1",
        "f1_macro": "macro_f1",
        "macro_f1_score": "macro_f1",
        "cv_macro_f1": "macro_f1",
    }
    for old_col, new_col in rename_candidates.items():
        if old_col in df.columns and new_col not in df.columns:
            df[new_col] = df[old_col]
    return df


def plot_model_comparison(raw_comparison: Any) -> go.Figure | None:
    """Biểu đồ đối chứng mô hình (RF vs DT vs k-NN, trước & sau IG/PCA) từ ``model_metrics.json``."""
    df = _normalize_metrics_records(raw_comparison)
    if df.empty or "name" not in df.columns:
        return None

    metric_specs = [
        ("top1_acc", "Top-1 Accuracy", COLOR_PRIMARY),
        ("top3_acc", "Top-3 Accuracy", COLOR_TEAL),
        ("macro_f1", "Macro F1-score", COLOR_AMBER),
    ]
    available = [m for m in metric_specs if m[0] in df.columns]
    if not available:
        return None

    fig = go.Figure()
    max_val = 0.0
    compact_text = len(df) >= 6
    for col, label, color in available:
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        if vals.max() <= 1.0:
            vals = vals * 100.0
        max_val = max(max_val, float(vals.max()))
        fig.add_trace(
            go.Bar(
                name=label,
                x=df["name"].astype(str),
                y=vals,
                marker_color=color,
                text=[f"{v:.1f}%" if compact_text else f"{v:.2f}%" for v in vals],
                textposition="outside",
                textfont=dict(size=10 if compact_text else 11.5),
                hovertemplate="<b>%{x}</b><br>" + label + ": <b>%{y:.2f}%</b><extra></extra>",
            )
        )

    _apply_clean_style(
        fig,
        title="Đối chứng mô hình: Random Forest vs Decision Tree vs k-NN (Tập Test)",
        height=460 if compact_text else 410,
        top_legend=True,
    )
    fig.update_layout(barmode="group")
    if compact_text:
        fig.update_xaxes(tickangle=-25, automargin=True)
    fig.update_yaxes(
        title="Điểm số (%)",
        ticksuffix="%",
        range=[0, max(max_val * 1.18, 10.0)],
        showgrid=True,
        gridcolor="#F1F5F9",
    )
    return fig


def plot_ablation_study(raw_ablation: Any) -> go.Figure | None:
    """Biểu đồ Ablation Study (HSV vs HOG vs LBP vs HSV+HOG+LBP)."""
    df = _normalize_metrics_records(raw_ablation)
    if df.empty or "name" not in df.columns:
        return None

    metric_specs = [
        ("top1_acc", "Top-1 Accuracy", COLOR_PRIMARY),
        ("top3_acc", "Top-3 Accuracy", COLOR_TEAL),
        ("macro_f1", "Macro F1-score", COLOR_AMBER),
    ]
    available = [m for m in metric_specs if m[0] in df.columns]
    if not available:
        return None

    fig = go.Figure()
    max_val = 0.0
    for col, label, color in available:
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        if vals.max() <= 1.0:
            vals = vals * 100.0
        max_val = max(max_val, float(vals.max()))
        fig.add_trace(
            go.Bar(
                name=label,
                x=df["name"].astype(str),
                y=vals,
                marker_color=color,
                text=[f"{v:.2f}%" for v in vals],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>" + label + ": <b>%{y:.2f}%</b><extra></extra>",
            )
        )

    _apply_clean_style(
        fig,
        title="Ablation Study: Đóng góp từng nhóm đặc trưng (HSV / HOG / LBP)",
        height=420,
        top_legend=True,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(
        title="Điểm số (%)",
        ticksuffix="%",
        range=[0, max(max_val * 1.18, 10.0)],
        showgrid=True,
        gridcolor="#F1F5F9",
    )
    return fig


def plot_per_class_extremes(
    per_class_df: pd.DataFrame,
    *,
    mode: str = "best",
    top_n: int = 12,
) -> go.Figure:
    """Biểu đồ Top-N loài dự đoán chính xác nhất hoặc khó nhận diện nhất (theo F1)."""
    if mode == "best":
        sub = per_class_df.sort_values(["f1", "recall"], ascending=[False, False]).head(top_n)
        sub = sub.iloc[::-1]
        color = COLOR_PRIMARY
        title = f"Top-{top_n} loài chim nhận diện tốt nhất (F1-score trên Test)"
    else:
        sub = per_class_df.sort_values(["f1", "recall"], ascending=[True, True]).head(top_n)
        sub = sub.iloc[::-1]
        color = COLOR_CORAL
        title = f"Top-{top_n} loài chim khó nhận diện nhất (F1-score trên Test)"

    fig = go.Figure(
        go.Bar(
            x=sub["f1"] * 100.0,
            y=sub["species"],
            orientation="h",
            marker_color=color,
            text=[f"{v * 100:.1f}% ({c}/{s})" for v, c, s in zip(sub["f1"], sub["correct"], sub["support"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>F1-score: <b>%{x:.1f}%</b><extra></extra>",
        )
    )
    _apply_clean_style(fig, title=title, height=400)
    fig.update_xaxes(title="F1-score (%)", ticksuffix="%", range=[0, 114])
    fig.update_yaxes(automargin=True)
    return fig


def plot_confusion_top_pairs(pairs_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Biểu đồ Top-N cặp loài chim dễ bị mô hình nhầm lẫn nhất."""
    if pairs_df.empty:
        return _apply_clean_style(go.Figure(), "Không có cặp loài nhầm lẫn", height=320)

    sub = pairs_df.head(top_n).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=sub["count"],
            y=sub["pair_label"],
            orientation="h",
            marker_color=COLOR_AMBER,
            text=[f"{c} ảnh ({r:.0f}%)" for c, r in zip(sub["count"], sub["error_rate_pct"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Số ảnh nhầm: <b>%{x}</b><extra></extra>",
        )
    )
    _apply_clean_style(
        fig,
        title=f"Top-{len(sub)} cặp loài dễ nhầm lẫn nhất (Nhãn thật → Dự đoán)",
        height=440,
    )
    fig.update_xaxes(title="Số ảnh bị nhầm trên tập Test", range=[0, float(sub["count"].max()) * 1.38])
    fig.update_yaxes(automargin=True)
    return fig


def plot_confusion_heatmap(
    cm: np.ndarray,
    classes: np.ndarray,
    label_map: dict[int, str],
    selected_indices: Sequence[int],
    title: str = "Ma trận nhầm lẫn (Confusion Matrix)",
) -> go.Figure:
    """Vẽ Heatmap ma trận nhầm lẫn cho nhóm loài được chọn."""
    idx = list(selected_indices)
    sub_cm = cm[np.ix_(idx, idx)]
    names = [label_map.get(int(classes[i]), f"Class {classes[i]}") for i in idx]

    fig = px.imshow(
        sub_cm,
        x=names,
        y=names,
        color_continuous_scale="Teal",
        text_auto=True,
        labels=dict(x="Loài dự đoán", y="Loài thực tế", color="Số ảnh"),
    )
    _apply_clean_style(fig, title=title, height=max(460, 28 * len(idx) + 140))
    fig.update_xaxes(tickangle=-40, side="bottom")
    fig.update_yaxes(automargin=True)
    return fig
