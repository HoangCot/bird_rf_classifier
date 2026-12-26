"""Nạp dữ liệu, mô hình có cache, CSS học thuật tiếng Việt và điều hướng dùng chung."""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys
from typing import Any

# Đảm bảo import được `src.*` dù chạy streamlit từ thư mục nào.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score
import streamlit as st

from src.feature_selection import transform_features
from src.predict import (
    BirdPredictor,
    apply_temperature_scaling,
    compute_expected_calibration_error,
    load_bird_info,
    load_label_map,
)

PROJECT_TITLE_VN = (
    "Xây dựng hệ thống nhận diện giống loài chim bằng kỹ thuật phân lớp "
    "dựa trên thuật toán Random Forest"
)
PROJECT_SHORT_TITLE = "Nhận diện 200 Loài Chim · Random Forest"

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
METADATA_DIR = DATA_DIR / "metadata"
FEATURES_DIR = DATA_DIR / "features"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

MODEL_METRICS_PATH = MODELS_DIR / "model_metrics.json"
RF_SUMMARY_PATH = MODELS_DIR / "rf_train_summary.json"
RF_CV_PATH = MODELS_DIR / "rf_cv_results.csv"
CALIBRATION_PATH = MODELS_DIR / "calibration.json"
SPLITS_PATH = METADATA_DIR / "splits.csv"
BIRD_INFO_PATH = METADATA_DIR / "bird_info.csv"
VERIFICATION_PATH = TABLES_DIR / "verification_summary.json"

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp, button, input, select, textarea {
    font-family: 'Be Vietnam Pro', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}

.stApp {
    background-color: #F5F8F7;
}

.block-container {
    padding-top: 3.6rem;
    padding-bottom: 2.75rem;
    max-width: 1320px;
}

/* Ẩn hoàn toàn menu tự sinh không dấu nếu Streamlit bật lại */
[data-testid="stSidebarNav"] {
    display: none !important;
}

/* Thanh bên (Sidebar) */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem;
}
.sidebar-brand {
    background: linear-gradient(145deg, #0B3B38 0%, #0F766E 100%);
    color: #FFFFFF;
    border-radius: 14px;
    padding: 1.05rem 1.1rem;
    margin-bottom: 1rem;
    box-shadow: 0 6px 16px rgba(11, 59, 56, 0.16);
}
.sidebar-brand-eyebrow {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #99F6E4;
    margin-bottom: 0.25rem;
}
.sidebar-brand-title {
    font-size: 1.02rem;
    font-weight: 800;
    line-height: 1.35;
    color: #FFFFFF;
    margin-bottom: 0.25rem;
}
.sidebar-brand-sub {
    font-size: 0.76rem;
    color: #CCFBF1;
    line-height: 1.4;
}
.sidebar-section-label {
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #64748B;
    margin: 0.85rem 0 0.45rem 0.15rem;
}
.sidebar-active-pill {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    background: #ECFDF5;
    border: 1px solid #99F6E4;
    border-left: 4px solid #0F766E;
    color: #0F4C4C;
    font-weight: 700;
    font-size: 0.88rem;
    padding: 0.58rem 0.78rem;
    border-radius: 10px;
    margin-bottom: 0.38rem;
}
.sidebar-info-box {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.85rem 0.95rem;
    margin-top: 0.9rem;
    font-size: 0.78rem;
    color: #475569;
    line-height: 1.55;
}
.sidebar-info-box b {
    color: #0F172A;
}

/* Tinh chỉnh nút điều hướng trang trong sidebar */
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
    border-radius: 10px !important;
    padding: 0.55rem 0.75rem !important;
    margin-bottom: 0.32rem !important;
    border: 1px solid transparent !important;
    transition: all 0.15s ease !important;
}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
    background: #F0FDFA !important;
    border-color: #CCFBF1 !important;
}

/* Hero Banner chính */
.hero-banner {
    background: linear-gradient(132deg, #093533 0%, #0F5E58 55%, #0F766E 100%);
    color: #FFFFFF;
    padding: 1.65rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 28px rgba(9, 53, 51, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.12);
}
.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(204, 251, 241, 0.35);
    color: #CCFBF1;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.7rem;
}
.hero-banner h1 {
    color: #FFFFFF !important;
    font-size: 1.68rem;
    font-weight: 800;
    margin: 0 0 0.5rem 0;
    line-height: 1.3;
    letter-spacing: -0.015em;
}
.hero-banner p {
    color: #E6FFFA;
    font-size: 0.94rem;
    margin: 0;
    line-height: 1.62;
    max-width: 980px;
}
.hero-banner code {
    background: rgba(255, 255, 255, 0.16) !important;
    color: #F0FDFA !important;
    padding: 0.08rem 0.4rem !important;
    border-radius: 5px !important;
    font-size: 0.86em !important;
}

/* Thẻ KPI 4 cột trang tổng quan */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3.5px solid #0F766E;
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    height: 100%;
}
.kpi-label {
    font-size: 0.74rem;
    font-weight: 700;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.22;
}
.kpi-sub {
    font-size: 0.79rem;
    color: #64748B;
    margin-top: 0.32rem;
    line-height: 1.45;
}

/* Lưới thẻ thông số tự co giãn (KHÔNG BAO GIỜ CẮT CHỮ) */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 0.65rem;
    margin: 0.75rem 0 0.85rem 0;
}
.stat-tile {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.72rem 0.88rem;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
}
.stat-tile-label {
    font-size: 0.73rem;
    font-weight: 600;
    color: #64748B;
    line-height: 1.3;
    margin-bottom: 0.25rem;
}
.stat-tile-value {
    font-size: 1.12rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.25;
    word-break: break-word;
}
.stat-tile-sub {
    font-size: 0.73rem;
    color: #64748B;
    margin-top: 0.2rem;
    line-height: 1.35;
}

/* Thẻ quy trình Khai phá Dữ liệu */
.stage-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #0F766E;
    border-radius: 12px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.7rem;
    box-shadow: 0 1px 5px rgba(15, 23, 42, 0.03);
}
.stage-title {
    font-weight: 700;
    color: #0B4F4A;
    font-size: 0.95rem;
    margin-bottom: 0.28rem;
}
.stage-desc {
    color: #334155;
    font-size: 0.86rem;
    line-height: 1.56;
    margin: 0;
}

/* Thẻ kết quả Hạng #1 nổi bật */
.pred-top1-card {
    background: linear-gradient(140deg, #F0FDFA 0%, #FFFFFF 65%);
    border: 1.5px solid #0F766E;
    border-radius: 16px;
    padding: 1.25rem 1.45rem;
    margin-bottom: 0.95rem;
    box-shadow: 0 6px 20px rgba(15, 118, 110, 0.09);
}
.pred-top-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
}
.pred-rank-badge {
    display: inline-block;
    background: #0F766E;
    color: #FFFFFF;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.22rem 0.68rem;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.conf-pill {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 0.22rem 0.68rem;
    border-radius: 999px;
}
.conf-high { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
.conf-medium { background: #CCFBF1; color: #115E59; border: 1px solid #5EEAD4; }
.conf-moderate { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
.conf-low { background: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }

.pred-species-title {
    font-size: 1.52rem;
    font-weight: 800;
    color: #0F172A;
    margin: 0.15rem 0 0.2rem 0;
    line-height: 1.22;
}
.pred-prob-stack {
    text-align: right;
}
.pred-prob-big {
    font-size: 2.05rem;
    font-weight: 800;
    color: #0F766E;
    line-height: 1.05;
}
.pred-prob-caption {
    font-size: 0.72rem;
    font-weight: 600;
    color: #475569;
    margin-top: 0.18rem;
}
.pred-meta-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.7rem;
    padding-top: 0.7rem;
    border-top: 1px solid #CCFBF1;
}
.pred-meta-chip {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.3rem 0.62rem;
    font-size: 0.78rem;
    color: #334155;
}
.pred-meta-chip b {
    color: #0F172A;
}

.info-callout {
    background: #F0FDFA;
    border: 1px solid #CCFBF1;
    border-left: 4px solid #0F766E;
    border-radius: 10px;
    padding: 0.78rem 1rem;
    font-size: 0.83rem;
    color: #134E4A;
    line-height: 1.55;
    margin: 0.55rem 0 0.85rem 0;
}

.attr-pill {
    display: inline-block;
    background: #EFF6F5;
    border: 1px solid #CCFBF1;
    color: #115E59;
    font-size: 0.81rem;
    font-weight: 500;
    padding: 0.26rem 0.65rem;
    border-radius: 8px;
    margin: 0.18rem 0.25rem 0.18rem 0;
}

/* Tinh chỉnh nút chính & tab */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 0.62rem 1.15rem !important;
    box-shadow: 0 4px 12px rgba(15, 118, 110, 0.22) !important;
}
.stButton > button[kind="primary"]:hover {
    filter: brightness(1.04);
}
.stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    font-weight: 600;
    padding: 0.5rem 0.9rem;
}
</style>
"""


def inject_custom_css() -> None:
    """Chèn CSS thiết kế thống nhất cho mọi trang Streamlit."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_stat_grid(items: list[tuple[str, str, str]]) -> None:
    """Hiển thị lưới thẻ thông số tự co giãn, không bao giờ cắt chữ ``...``.

    Mỗi phần tử có dạng ``(nhãn, giá_trị, chú_thích_phụ)``.
    """
    tiles_html: list[str] = []
    for label, value, sub in items:
        sub_html = f"<div class='stat-tile-sub'>{html.escape(sub)}</div>" if sub else ""
        tiles_html.append(
            "<div class='stat-tile'>"
            f"<div class='stat-tile-label'>{html.escape(label)}</div>"
            f"<div class='stat-tile-value'>{html.escape(value)}</div>"
            f"{sub_html}"
            "</div>"
        )
    st.markdown(f"<div class='stat-grid'>{''.join(tiles_html)}</div>", unsafe_allow_html=True)


def render_sidebar_nav(active_page: str = "home") -> None:
    """Hiển thị thương hiệu đề tài & thanh điều hướng tiếng Việt có dấu đầy đủ."""
    nav_items = [
        ("home", "app.py", "Tổng quan đề tài", "🏠"),
        ("predict", "pages/1_Nhan_dien_anh.py", "Nhận diện loài chim", "🔍"),
        ("analysis", "pages/2_Phan_tich_mo_hinh.py", "Phân tích mô hình & EDA", "📊"),
    ]

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-eyebrow">Đồ án môn Khai phá Dữ liệu</div>
                <div class="sidebar-brand-title">Nhận diện 200 Loài Chim</div>
                <div class="sidebar-brand-sub">Phân lớp bằng thuật toán Random Forest · CUB-200-2011</div>
            </div>
            <div class="sidebar-section-label">Điều hướng chức năng</div>
            """,
            unsafe_allow_html=True,
        )

        for key, page_path, label, icon in nav_items:
            if key == active_page:
                st.markdown(
                    f"<div class='sidebar-active-pill'><span>{icon}</span><span>{html.escape(label)}</span></div>",
                    unsafe_allow_html=True,
                )
            else:
                try:
                    st.page_link(page_path, label=label, icon=icon, width="stretch")
                except Exception:
                    st.markdown(f"<div style='padding:0.4rem 0.7rem; color:#475569; font-size:0.86rem;'>{icon} {html.escape(label)}</div>", unsafe_allow_html=True)

        st.markdown(
            """
            <div class="sidebar-info-box">
                <b>Quy trình phân lớp Random Forest</b><br>
                • Tiền xử lý: ROI + GrabCut + Blur 3×3 + CLAHE (128×128)<br>
                • Đặc trưng: HSV (512) + HOG (1,764) + LBP (40)<br>
                • Chọn lọc: StandardScaler + Information Gain (1,100 chiều)<br>
                • Phân lớp: Random Forest (500 cây, 200 lớp) + Hiệu chuẩn OOB
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sidebar_brand() -> None:
    """Tương thích ngược với các trang cũ — gọi ``render_sidebar_nav('home')``."""
    render_sidebar_nav("home")


@st.cache_resource(show_spinner="Đang nạp mô hình Random Forest (500 cây) và bộ biến đổi đặc trưng...")
def get_predictor() -> BirdPredictor:
    """Nạp và giữ duy nhất một thực thể BirdPredictor trong bộ nhớ cho toàn ứng dụng."""
    return BirdPredictor(
        models_dir=MODELS_DIR,
        label_map_path=MODELS_DIR / "label_map.json",
        bird_info_path=BIRD_INFO_PATH,
        calibration_path=CALIBRATION_PATH,
    )


@st.cache_data(show_spinner=False)
def load_splits_df() -> pd.DataFrame | None:
    if not SPLITS_PATH.is_file():
        return None
    return pd.read_csv(SPLITS_PATH)


@st.cache_data(show_spinner=False)
def load_bird_info_df() -> pd.DataFrame | None:
    if not BIRD_INFO_PATH.is_file():
        return None
    return pd.read_csv(BIRD_INFO_PATH)


@st.cache_data(show_spinner=False)
def load_bird_info_map() -> dict[int, dict[str, Any]]:
    return load_bird_info(BIRD_INFO_PATH)


@st.cache_data(show_spinner=False)
def load_label_map_cached() -> dict[int, str]:
    if not (MODELS_DIR / "label_map.json").is_file():
        return {}
    return load_label_map(MODELS_DIR / "label_map.json")


@st.cache_data(show_spinner=False)
def load_json_if_exists(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv_if_exists(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    if not path.is_file():
        return None
    return pd.read_csv(path)


def check_system_artifacts() -> list[dict[str, Any]]:
    """Kiểm tra nhanh trạng thái sẵn sàng của các tệp dữ liệu và mô hình."""
    items = [
        ("Mô hình Random Forest (500 cây)", MODELS_DIR / "rf_model.joblib", True),
        ("Bộ chuẩn hóa StandardScaler", MODELS_DIR / "scaler.joblib", True),
        ("Bộ chọn lọc Information Gain", MODELS_DIR / "selector_pca.joblib", True),
        ("Hiệu chuẩn xác suất OOB (calibration.json)", CALIBRATION_PATH, False),
        ("Ánh xạ 200 loài (label_map.json)", MODELS_DIR / "label_map.json", True),
        ("Thông tin loài (bird_info.csv)", BIRD_INFO_PATH, True),
        ("Bảng chia 80/20 (splits.csv)", SPLITS_PATH, True),
        ("Nhật ký 5-Fold CV (rf_cv_results.csv)", RF_CV_PATH, False),
        ("Tổng kết huấn luyện (rf_train_summary.json)", RF_SUMMARY_PATH, False),
        ("Báo cáo đối chứng (model_metrics.json)", MODEL_METRICS_PATH, False),
    ]
    rows: list[dict[str, Any]] = []
    for label, path, required in items:
        exists = path.is_file()
        size_mb = round(path.stat().st_size / (1024 * 1024), 2) if exists else 0.0
        rows.append(
            {
                "Thành phần": label,
                "Đường dẫn": str(path.relative_to(PROJECT_ROOT)),
                "Bắt buộc": "Có" if required else "Tùy chọn / Báo cáo",
                "Trạng thái": "Sẵn sàng" if exists else "Chưa có",
                "Dung lượng (MB)": size_mb if exists else None,
                "exists": exists,
                "required": required,
            }
        )
    return rows


def list_report_figures() -> list[Path]:
    """Liệt kê tất cả tệp ảnh báo cáo (.png/.jpg/.jpeg) trong reports/figures/."""
    if not FIGURES_DIR.is_dir():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted(
        [p for p in FIGURES_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: p.name.lower(),
    )


def list_report_tables() -> list[Path]:
    """Liệt kê tất cả bảng .csv trong reports/tables/."""
    if not TABLES_DIR.is_dir():
        return []
    return sorted(
        [p for p in TABLES_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".csv"],
        key=lambda p: p.name.lower(),
    )


@st.cache_data(show_spinner="Đang tính đánh giá chi tiết và hiệu chuẩn trên 2,358 ảnh tập Test...")
def evaluate_rf_on_test_set() -> dict[str, Any] | None:
    """Đánh giá trực tiếp mô hình RF trên X_test.npy / y_test.npy (có cache).

    Bao gồm Top-1/Top-3/Macro F1, hiệu năng từng loài, ma trận nhầm lẫn,
    cặp loài dễ nhầm nhất và chỉ số kiểm chứng hiệu chuẩn xác suất (ECE & Reliability).
    """
    x_test_path = FEATURES_DIR / "X_test.npy"
    y_test_path = FEATURES_DIR / "y_test.npy"
    if not (x_test_path.is_file() and y_test_path.is_file()):
        return None

    predictor = get_predictor()
    X_test = np.load(x_test_path).astype(np.float32, copy=False)
    y_test = np.load(y_test_path).astype(np.int64, copy=False)

    X_sel = transform_features(
        X_test,
        scaler=predictor.artifacts.scaler,
        selector=predictor.artifacts.selector,
    )
    y_proba = predictor.artifacts.model.predict_proba(X_sel)
    classes = np.asarray(predictor.artifacts.model.classes_, dtype=np.int64)
    y_pred = classes[np.argmax(y_proba, axis=1)]

    top1 = float(accuracy_score(y_test, y_pred))
    top3 = float(top_k_accuracy_score(y_test, y_proba, k=3, labels=classes))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    # Kiểm chứng hiệu chuẩn xác suất trên tập Test với tham số T đã fit hoàn toàn trên OOB Train
    temp = predictor.temperature
    y_proba_cal = apply_temperature_scaling(y_proba, temperature=temp)
    ece_raw, rel_raw_df = compute_expected_calibration_error(y_proba, y_test, classes, n_bins=10)
    ece_cal, rel_cal_df = compute_expected_calibration_error(y_proba_cal, y_test, classes, n_bins=10)

    class_to_col = {int(c): idx for idx, c in enumerate(classes)}
    y_cols = np.array([class_to_col[int(lbl)] for lbl in y_test], dtype=np.int64)
    y_oh = np.zeros_like(y_proba, dtype=np.float64)
    y_oh[np.arange(len(y_test)), y_cols] = 1.0
    brier_raw = float(np.mean(np.sum((y_proba - y_oh) ** 2, axis=1)))
    brier_cal = float(np.mean(np.sum((y_proba_cal - y_oh) ** 2, axis=1)))
    avg_nonzero_classes = float((y_proba > 0).sum(axis=1).mean())

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    label_map = predictor.artifacts.label_map

    per_class_f1 = f1_score(y_test, y_pred, labels=classes, average=None, zero_division=0)
    per_class_rows: list[dict[str, Any]] = []
    for idx, cid in enumerate(classes):
        support = int(cm[idx].sum())
        correct = int(cm[idx, idx])
        recall = correct / support if support > 0 else 0.0
        pred_total = int(cm[:, idx].sum())
        precision = correct / pred_total if pred_total > 0 else 0.0
        per_class_rows.append(
            {
                "class_id": int(cid),
                "species": label_map.get(int(cid), f"Class {cid}"),
                "support": support,
                "correct": correct,
                "precision": precision,
                "recall": recall,
                "f1": float(per_class_f1[idx]),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)

    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    pair_rows: list[dict[str, Any]] = []
    nz_true, nz_pred = np.nonzero(cm_off)
    for t_idx, p_idx in zip(nz_true, nz_pred):
        count = int(cm_off[t_idx, p_idx])
        t_cid = int(classes[t_idx])
        p_cid = int(classes[p_idx])
        t_name = label_map.get(t_cid, f"Class {t_cid}")
        p_name = label_map.get(p_cid, f"Class {p_cid}")
        t_support = int(cm[t_idx].sum())
        pair_rows.append(
            {
                "true_class_id": t_cid,
                "true_species": t_name,
                "pred_class_id": p_cid,
                "pred_species": p_name,
                "pair_label": f"{t_name} → {p_name}",
                "count": count,
                "error_rate_pct": round(count / t_support * 100.0, 1) if t_support > 0 else 0.0,
            }
        )
    confused_pairs_df = (
        pd.DataFrame(pair_rows)
        .sort_values(["count", "error_rate_pct"], ascending=[False, False])
        .reset_index(drop=True)
    )

    return {
        "n_test": int(len(y_test)),
        "top1_acc": top1,
        "top3_acc": top3,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "temperature": temp,
        "ece_raw": ece_raw,
        "ece_cal": ece_cal,
        "brier_raw": brier_raw,
        "brier_cal": brier_cal,
        "mean_top1_prob_raw": float(y_proba.max(axis=1).mean()),
        "mean_top1_prob_cal": float(y_proba_cal.max(axis=1).mean()),
        "avg_nonzero_classes": avg_nonzero_classes,
        "reliability_raw_df": rel_raw_df,
        "reliability_cal_df": rel_cal_df,
        "cm": cm,
        "classes": classes,
        "per_class_df": per_class_df,
        "confused_pairs_df": confused_pairs_df,
    }


@st.cache_data(show_spinner=False)
def list_available_test_samples() -> pd.DataFrame:
    """Liệt kê các ảnh mẫu tập Test sẵn có trong ``data/processed/test/`` kèm metadata."""
    test_img_dir = PROCESSED_DIR / "test"
    test_mask_dir = test_img_dir / "masks"
    if not (test_img_dir.is_dir() and test_mask_dir.is_dir() and SPLITS_PATH.is_file()):
        return pd.DataFrame()

    splits = pd.read_csv(SPLITS_PATH)
    test_df = splits[splits["split"] == "test"][
        ["image_id", "class_id", "class_name", "raw_class_name", "rel_path"]
    ].copy()
    existing_ids = {
        int(p.stem)
        for p in test_img_dir.glob("*.png")
        if p.stem.isdigit() and (test_mask_dir / p.name).is_file()
    }
    test_df = test_df[test_df["image_id"].isin(existing_ids)].sort_values(
        ["class_name", "image_id"]
    )
    return test_df.reset_index(drop=True)
