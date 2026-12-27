"""Trang tổng quan đề tài & điều hướng — Ứng dụng Web Streamlit.

Đề tài: Xây dựng hệ thống nhận diện giống loài chim bằng kỹ thuật phân lớp
dựa trên thuật toán Random Forest.

Khởi chạy từ thư mục gốc dự án::

    streamlit run app/app.py
"""

from __future__ import annotations

from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _p in (str(PROJECT_ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd
import streamlit as st

from components.loader import (
    CALIBRATION_PATH,
    MODEL_METRICS_PATH,
    PROJECT_TITLE_VN,
    RF_SUMMARY_PATH,
    VERIFICATION_PATH,
    check_system_artifacts,
    inject_custom_css,
    load_json_if_exists,
    load_splits_df,
    render_sidebar_nav,
)

st.set_page_config(
    page_title=PROJECT_TITLE_VN,
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
render_sidebar_nav("home")

# --- Nạp dữ liệu tổng quan ---
splits_df = load_splits_df()
rf_summary = load_json_if_exists(str(RF_SUMMARY_PATH))
verification = load_json_if_exists(str(VERIFICATION_PATH))
model_metrics = load_json_if_exists(str(MODEL_METRICS_PATH))
calibration_info = load_json_if_exists(str(CALIBRATION_PATH))

total_images = len(splits_df) if splits_df is not None else 11787
n_train = int((splits_df["split"] == "train").sum()) if splits_df is not None else 9429
n_test = int((splits_df["split"] == "test").sum()) if splits_df is not None else 2358
n_classes = int(splits_df["class_id"].nunique()) if splits_df is not None else 200

feat_in = (
    rf_summary.get("feature_dimensions", {}).get("input", 2316)
    if rf_summary
    else 2316
)
feat_sel = (
    rf_summary.get("feature_dimensions", {}).get("selected_ig", 1100)
    if rf_summary
    else 1100
)
reduction_pct = (1.0 - feat_sel / feat_in) * 100.0 if feat_in else 0.0

test_metrics = (rf_summary or {}).get("test_sanity_metrics") or {}
top1_acc = float(test_metrics.get("top1_acc", 0.0)) * 100.0
top3_acc = float(test_metrics.get("top3_acc", 0.0)) * 100.0
macro_f1 = float(test_metrics.get("macro_f1", 0.0)) * 100.0

# --- Hero Banner với đúng tên đề tài chính thức ---
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-badge">Đồ án môn Khai phá Dữ liệu · Bộ dữ liệu CUB-200-2011 (200 loài chim)</div>
        <h1>{PROJECT_TITLE_VN}</h1>
        <p>
            Hệ thống khai phá dữ liệu khép kín từ làm sạch ảnh &amp; metadata, tách nền <b>GrabCut + CLAHE</b>,
            trích xuất đặc trưng lai <b>HSV + HOG + LBP (2,316 chiều)</b>, chọn lọc <b>Information Gain (1,100 chiều)</b>,
            huấn luyện <b>Random Forest (500 cây)</b> với Stratified 5-Fold CV và hiệu chuẩn xác suất OOB phục vụ nhận diện Top-3 thời gian thực.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Điều hướng nhanh ---
nav1, nav2 = st.columns(2, gap="medium")
with nav1:
    st.page_link(
        "pages/1_Nhan_dien_anh.py",
        label="Nhận diện loài chim từ ảnh (Tải ảnh · Cắt khung ROI · Top-3)",
        icon="🔍",
        width="stretch",
    )
with nav2:
    st.page_link(
        "pages/2_Phan_tich_mo_hinh.py",
        label="Phân tích mô hình & EDA (Dữ liệu · 5-Fold CV · Hiệu chuẩn · Lỗi)",
        icon="📊",
        width="stretch",
    )

st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

# --- 4 Thẻ KPI Tổng quan ---
k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Bộ dữ liệu CUB-200-2011</div>
            <div class="kpi-value">{total_images:,} ảnh</div>
            <div class="kpi-sub">{n_classes} loài · Train {n_train:,} (80%) / Test {n_test:,} (20%)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Không gian đặc trưng</div>
            <div class="kpi-value">{feat_in:,} → {feat_sel:,}</div>
            <div class="kpi-sub">HSV (512) + HOG (1,764) + LBP (40) · Giảm {reduction_pct:.1f}% qua IG</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Top-1 / Top-3 (Tập Test)</div>
            <div class="kpi-value">{top1_acc:.2f}% / {top3_acc:.2f}%</div>
            <div class="kpi-sub">Gấp ~{top1_acc / 0.5:.1f}× dự đoán ngẫu nhiên (0.50% trên 200 loài)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    n_trees = (rf_summary or {}).get("best_rf_params", {}).get("n_estimators", 500)
    cal_temp = (calibration_info or {}).get("temperature")
    cal_note = f"Hiệu chuẩn OOB T={cal_temp:.3f}" if cal_temp else "5-Fold CV · balanced_subsample"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Macro F1-score (Test)</div>
            <div class="kpi-value">{macro_f1:.2f}%</div>
            <div class="kpi-sub">Random Forest ({n_trees} cây) · {cal_note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# --- Kiến trúc quy trình Khai phá Dữ liệu 5 giai đoạn ---
st.subheader("Quy trình Khai phá Dữ liệu (5 giai đoạn phân lớp Random Forest)")
col_left, col_right = st.columns([1.22, 1.0], gap="large")

with col_left:
    stages = [
        (
            "1. Làm sạch Dữ liệu & Chuẩn bị Metadata (Hoàng)",
            "Khóa chuẩn 11,788 bản ghi từ images.txt, loại 1 ảnh trùng MD5 (ID 3340) còn 11,787 ảnh sạch; "
            "chuyển hướng 8 ảnh xám 1 kênh sang bản *_rgb.jpg tương ứng; kẹp biên 30 bounding box vượt ảnh; "
            "chia Stratified Train/Test 80/20 (random_state=42) và tổng hợp bird_info.csv.",
        ),
        (
            "2. Tiền xử lý Ảnh & Trích xuất Đặc trưng (Huân)",
            "Cắt ROI theo bounding box, nới 10% vùng biên chạy GrabCut 3 vòng (có cơ chế fallback an toàn khi mask rỗng), "
            "làm mượt Gaussian Blur 3×3, cân bằng sáng CLAHE trên kênh L (Lab) và resize giữ tỷ lệ 128×128. "
            "Trích xuất vector float32 2,316 chiều: HSV (512) + HOG (1,764) + LBP (40).",
        ),
        (
            "3. Chọn lọc Đặc trưng & Huấn luyện Random Forest (Sáng)",
            "Chuẩn hóa StandardScaler và chọn lọc Information Gain (SelectKBest k=1,100) tuyệt đối chỉ fit trên tập Train "
            "(và độc lập trong từng fold của Stratified 5-Fold CV) để chống rò rỉ dữ liệu. Giữ 100% LBP (40/40), "
            "57.4% HSV (294/512) và 43.4% HOG (766/1,764), huấn luyện Random Forest tối ưu 500 cây.",
        ),
        (
            "4. Đối chứng Mô hình & Phân tích Lỗi (Đăng)",
            "Đối chứng thực nghiệm trên cùng tập Train/Test: Random Forest vs Decision Tree vs k-NN (trước & sau IG), "
            "Ablation Study từng khối HSV / HOG / LBP, phân tích ma trận nhầm lẫn và xuất model_metrics.json cho Web tự nạp.",
        ),
        (
            "5. Luồng Suy luận, Hiệu chuẩn Xác suất & Web Streamlit (Huy)",
            "Đóng gói src/predict.py tái sử dụng nguyên vẹn pipeline tiền xử lý + trích xuất đặc trưng của Huân và "
            "mô hình Random Forest của Sáng, bổ sung hiệu chuẩn xác suất OOB (Temperature Scaling — giảm ECE hơn 5 lần) "
            "cùng giao diện Web trực quan cắt ROI, dự đoán Top-3 và phân tích mô hình.",
        ),
    ]
    for title, desc in stages:
        st.markdown(
            f"""
            <div class="stage-card">
                <div class="stage-title">{title}</div>
                <p class="stage-desc">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

with col_right:
    st.markdown("#### Thông số mô hình Random Forest đang triển khai")
    if rf_summary:
        best_p = rf_summary.get("best_rf_params", {})
        cv_m = rf_summary.get("best_cv_metrics", {})
        cal_text = (
            f"OOB Temperature Scaling (T = {calibration_info['temperature']:.4f}, fit trên 9,429 mẫu Train)"
            if calibration_info and "temperature" in calibration_info
            else "Chưa bật (T = 1.0)"
        )
        spec_df = pd.DataFrame(
            [
                ("Thuật toán phân lớp", "RandomForestClassifier (scikit-learn)"),
                ("Phiên bản scikit-learn", str(rf_summary.get("sklearn_version", "1.10.0"))),
                ("Chọn lọc đặc trưng", f"StandardScaler + Information Gain (k = {feat_sel:,} / {feat_in:,})"),
                ("Số cây quyết định (n_estimators)", str(best_p.get("n_estimators", 500))),
                ("Độ sâu tối đa (max_depth)", str(best_p.get("max_depth", "None (không giới hạn)"))),
                ("Số đặc trưng mỗi nút (max_features)", str(best_p.get("max_features", "sqrt"))),
                ("min_samples_split / min_samples_leaf", f"{best_p.get('min_samples_split', 5)} / {best_p.get('min_samples_leaf', 1)}"),
                ("Cân bằng lớp (class_weight)", str(best_p.get("class_weight", "balanced_subsample"))),
                ("Hiệu chuẩn xác suất hậu nghiệm", cal_text),
                (
                    "Stratified 5-Fold CV (Top-1 / Top-3)",
                    f"{cv_m.get('top1_acc_mean', 0)*100:.2f}% ± {cv_m.get('top1_acc_std', 0)*100:.2f}%  |  "
                    f"{cv_m.get('top3_acc_mean', 0)*100:.2f}% ± {cv_m.get('top3_acc_std', 0)*100:.2f}%",
                ),
                (
                    "Stratified 5-Fold CV (Macro F1)",
                    f"{cv_m.get('macro_f1_mean', 0)*100:.2f}% ± {cv_m.get('macro_f1_std', 0)*100:.2f}%",
                ),
            ],
            columns=["Hạng mục", "Giá trị"],
        )
        st.dataframe(spec_df, width="stretch", hide_index=True)

    if verification:
        st.markdown("#### Xác minh toàn vẹn dữ liệu đặc trưng (11,787 ảnh)")
        sc = verification.get("status_counts", {})
        recheck = verification.get("recheck", {})
        st.info(
            f"Đã xác minh toàn vẹn **{verification.get('counts', {}).get('total', 11787):,} ảnh** "
            f"(GrabCut thành công: **{sc.get('grabcut_ok', 0):,}**, fallback mask rỗng: **{sc.get('fallback_empty_mask', 0):,}**, "
            f"fallback toàn khung: **{sc.get('fallback_full_frame', 0):,}**). "
            f"Sai lệch tái trích xuất tối đa: `{recheck.get('max_abs_diff', 0.0)}`."
        )

    st.markdown("#### Trạng thái tài nguyên & Artifact hệ thống")
    artifact_rows = check_system_artifacts()
    artifact_df = pd.DataFrame(
        [
            {
                "Thành phần": r["Thành phần"],
                "Trạng thái": r["Trạng thái"],
                "MB": r["Dung lượng (MB)"],
            }
            for r in artifact_rows
        ]
    )
    st.dataframe(artifact_df, width="stretch", hide_index=True)
    if model_metrics is None:
        st.caption(
            "Ghi chú: Tệp `models/model_metrics.json` (từ bước đối chứng của Thành viên 4 — Đăng) chưa có mặt. "
            "Trang Phân tích mô hình vẫn tự động hiển thị đầy đủ EDA, 5-Fold CV, Feature Importance, Kiểm chứng hiệu chuẩn và Phân tích lỗi tập Test."
        )

st.markdown("---")

with st.expander("Bảng phân công nhiệm vụ 5 thành viên trong nhóm đồ án", expanded=False):
    team_df = pd.DataFrame(
        [
            ("1. Hoàng", "Làm sạch dữ liệu, Chuẩn bị Metadata & EDA", "scripts/clean_step*.py, data/metadata/splits.csv, bird_info.csv, label_map.json"),
            ("2. Huân", "Tiền xử lý ảnh (ROI/GrabCut/CLAHE) & Trích xuất đặc trưng", "src/preprocessing.py, src/features.py, scripts/build_features.py, tests/test_features.py"),
            ("3. Sáng", "Chọn lọc đặc trưng (IG) & Huấn luyện Random Forest 5-Fold CV", "src/feature_selection.py, src/train.py, models/scaler.joblib, selector_pca.joblib, rf_model.joblib"),
            ("4. Đăng", "Đối chứng mô hình (RF vs DT vs k-NN), Ablation & Phân tích lỗi", "src/compare_models.py, src/evaluate.py, scripts/run_experiments.py, models/model_metrics.json"),
            ("5. Huy", "Luồng dự đoán (Inference), Hiệu chuẩn OOB & Ứng dụng Web Streamlit", "src/predict.py, tests/test_pipeline.py, app/*, models/calibration.json, requirements.txt, .gitignore"),
        ],
        columns=["Thành viên", "Vai trò chính", "Tệp phụ trách"],
    )
    st.dataframe(team_df, width="stretch", hide_index=True)
