"""Trang 2: Phân tích Mô hình, EDA, Đối chứng, Hiệu chuẩn & Phân tích Lỗi.

Tự động nạp dữ liệu từ:
- ``models/model_metrics.json`` (do Thành viên 4 — Đăng xuất, nếu đã có)
- ``reports/figures/*.png`` & ``reports/tables/*.csv``
- ``models/rf_train_summary.json``, ``models/rf_cv_results.csv``, ``models/calibration.json``
- ``models/selector_pca.joblib`` & ``models/rf_model.joblib`` (IG scores & Feature Importance)
- ``data/metadata/splits.csv``, ``data/metadata/bird_info.csv``
- ``data/features/X_test.npy``, ``data/features/y_test.npy`` (đánh giá chi tiết & hiệu chuẩn)
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR.parent
for _p in (str(PROJECT_ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import streamlit as st

from components.charts import (
    plot_ablation_study,
    plot_class_distribution,
    plot_confusion_heatmap,
    plot_confusion_top_pairs,
    plot_cv_stage1_ig,
    plot_cv_stage2_tuning,
    plot_feature_block_breakdown,
    plot_feature_importance_by_block,
    plot_ig_distribution_by_block,
    plot_model_comparison,
    plot_per_class_extremes,
    plot_preprocessing_status,
    plot_reliability_diagram,
    plot_top_features_importance,
)
from components.loader import (
    MODEL_METRICS_PATH,
    PROJECT_TITLE_VN,
    RF_CV_PATH,
    RF_SUMMARY_PATH,
    VERIFICATION_PATH,
    evaluate_rf_on_test_set,
    get_predictor,
    inject_custom_css,
    list_report_figures,
    list_report_tables,
    load_bird_info_df,
    load_csv_if_exists,
    load_json_if_exists,
    load_splits_df,
    render_sidebar_nav,
    render_stat_grid,
)

st.set_page_config(
    page_title=f"Phân tích mô hình & EDA — {PROJECT_TITLE_VN}",
    page_icon="📊",
    layout="wide",
)

inject_custom_css()
render_sidebar_nav("analysis")

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-badge">Phân tích Khai phá Dữ liệu · Đánh giá, Hiệu chuẩn &amp; Đối chứng</div>
        <h1>Phân tích Dữ liệu, Đặc trưng &amp; Hiệu năng Mô hình Random Forest</h1>
        <p>
            Đề tài: <b>{PROJECT_TITLE_VN}</b>.<br>
            Tổng hợp trực quan kết quả EDA bộ <b>CUB-200-2011</b>, chọn lọc <b>Information Gain</b>,
            nhật ký <b>Stratified 5-Fold CV</b>, Gini Feature Importance, đối chứng mô hình từ
            <code>model_metrics.json</code> + <code>reports/</code>, kiểm chứng hiệu chuẩn xác suất và phân tích lỗi tập Test.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Nạp dữ liệu dùng chung ---
splits_df = load_splits_df()
bird_info_df = load_bird_info_df()
rf_summary = load_json_if_exists(str(RF_SUMMARY_PATH))
rf_cv_df = load_csv_if_exists(str(RF_CV_PATH))
verification = load_json_if_exists(str(VERIFICATION_PATH))
model_metrics = load_json_if_exists(str(MODEL_METRICS_PATH))
report_figures = list_report_figures()
report_tables = list_report_tables()

tab_eda, tab_feat, tab_train, tab_compare, tab_error = st.tabs(
    [
        "1. EDA Dữ liệu CUB-200",
        "2. Tiền xử lý & Đặc trưng",
        "3. Huấn luyện 5-Fold CV & Importance",
        "4. Đối chứng & Báo cáo",
        "5. Đánh giá, Hiệu chuẩn & Lỗi (Test)",
    ]
)

# =====================================================================
# TAB 1: EDA DỮ LIỆU CUB-200-2011
# =====================================================================
with tab_eda:
    st.subheader("Khám phá bộ dữ liệu sạch CUB-200-2011 (`splits.csv` & `bird_info.csv`)")
    if splits_df is None:
        st.warning("Không tìm thấy `data/metadata/splits.csv`.")
    else:
        n_total = len(splits_df)
        n_train = int((splits_df["split"] == "train").sum())
        n_test = int((splits_df["split"] == "test").sum())
        n_gray = int(splits_df["is_grayscale"].sum()) if "is_grayscale" in splits_df.columns else 0
        n_clamped = int(splits_df["was_clamped"].sum()) if "was_clamped" in splits_df.columns else 0
        per_cls = splits_df.groupby(["class_id", "class_name"], as_index=False).size().rename(columns={"size": "num_images"})
        n_under55 = int((per_cls["num_images"] < 55).sum())

        render_stat_grid(
            [
                ("Tổng ảnh sạch", f"{n_total:,}", "Loại 1 ảnh trùng MD5 (ID 3340)"),
                ("Tập huấn luyện (80%)", f"{n_train:,}", "Stratified theo 200 loài"),
                ("Tập kiểm thử (20%)", f"{n_test:,}", "8–12 ảnh mỗi loài"),
                ("Chuẩn hóa đầu vào", f"{n_gray} ảnh xám → RGB", f"Kẹp biên {n_clamped} bbox"),
                ("Loài < 55 ảnh", f"{n_under55} / 200 loài", f"Min {int(per_cls['num_images'].min())} · Max {int(per_cls['num_images'].max())}"),
            ]
        )

        st.plotly_chart(plot_class_distribution(splits_df), width="stretch")

        c_low, c_split = st.columns(2, gap="large")
        with c_low:
            st.markdown("#### 10 loài có ít ảnh nhất (lý do dùng Stratified & `balanced_subsample`)")
            train_counts = splits_df[splits_df["split"] == "train"].groupby("class_id").size()
            test_counts = splits_df[splits_df["split"] == "test"].groupby("class_id").size()
            low_df = per_cls.sort_values("num_images", ascending=True).head(10).copy()
            low_df["Train"] = low_df["class_id"].map(train_counts).astype(int)
            low_df["Test"] = low_df["class_id"].map(test_counts).astype(int)
            low_df = low_df.rename(
                columns={"class_id": "Mã lớp", "class_name": "Tên loài", "num_images": "Tổng ảnh"}
            )
            st.dataframe(low_df, width="stretch", hide_index=True)

        with c_split:
            st.markdown("#### Thống kê kích thước ảnh gốc & khung Bounding Box")
            size_stats = pd.DataFrame(
                [
                    ("Chiều rộng ảnh (px)", int(splits_df["width"].min()), round(float(splits_df["width"].mean()), 1), int(splits_df["width"].max())),
                    ("Chiều cao ảnh (px)", int(splits_df["height"].min()), round(float(splits_df["height"].mean()), 1), int(splits_df["height"].max())),
                    ("Chiều rộng bbox (px)", int(splits_df["bbox_w"].min()), round(float(splits_df["bbox_w"].mean()), 1), int(splits_df["bbox_w"].max())),
                    ("Chiều cao bbox (px)", int(splits_df["bbox_h"].min()), round(float(splits_df["bbox_h"].mean()), 1), int(splits_df["bbox_h"].max())),
                ],
                columns=["Thuộc tính", "Min", "Trung bình", "Max"],
            )
            st.dataframe(size_stats, width="stretch", hide_index=True)

            if bird_info_df is not None:
                st.markdown("#### Tra cứu nhanh 200 loài chim (`bird_info.csv`)")
                query = st.text_input("Tìm kiếm theo tên loài hoặc đặc điểm (ví dụ: Warbler, red, blue...)", value="")
                view_bi = bird_info_df[["class_id", "display_name", "num_images", "top_attributes"]].copy()
                if query.strip():
                    mask_q = (
                        view_bi["display_name"].str.contains(query.strip(), case=False, na=False)
                        | view_bi["top_attributes"].str.contains(query.strip(), case=False, na=False)
                    )
                    view_bi = view_bi[mask_q]
                st.dataframe(
                    view_bi.rename(
                        columns={
                            "class_id": "ID",
                            "display_name": "Tên loài",
                            "num_images": "Số ảnh",
                            "top_attributes": "Đặc điểm nhận dạng tiêu biểu",
                        }
                    ),
                    width="stretch",
                    height=260,
                    hide_index=True,
                )

# =====================================================================
# TAB 2: TIỀN XỬ LÝ & ĐẶC TRƯNG (HSV + HOG + LBP + IG)
# =====================================================================
with tab_feat:
    st.subheader("Phân tích tiền xử lý ảnh & chọn lọc đặc trưng Information Gain")

    predictor = get_predictor()
    selector = predictor.artifacts.selector
    ig_scores = np.asarray(selector.scores_, dtype=np.float64) if hasattr(selector, "scores_") else None
    selected_mask = np.asarray(selector.get_support(), dtype=bool) if hasattr(selector, "get_support") else None

    c_f1, c_f2 = st.columns(2, gap="large")
    with c_f1:
        st.plotly_chart(plot_feature_block_breakdown(selected_mask), width="stretch")
    with c_f2:
        if verification and "status_counts" in verification:
            st.plotly_chart(plot_preprocessing_status(verification["status_counts"]), width="stretch")
        else:
            st.info("Chưa tìm thấy `reports/tables/verification_summary.json`.")

    if ig_scores is not None and selected_mask is not None:
        st.plotly_chart(plot_ig_distribution_by_block(ig_scores, selected_mask), width="stretch")
        st.caption(
            "Nhận xét: Toàn bộ 40/40 chiều LBP (100%) và 294/512 chiều HSV (57.4%) được giữ lại nhờ điểm "
            "Information Gain cao, trong khi 998 chiều HOG vùng viền/nền ít thông tin được loại bỏ."
        )

    prep_figs = [
        p for p in report_figures if "pipeline" in p.name.lower() or "grabcut" in p.name.lower()
    ]
    if prep_figs:
        st.markdown("#### Hình minh họa quy trình tiền xử lý (`reports/figures/`)")
        cols_img = st.columns(len(prep_figs))
        for col, fig_path in zip(cols_img, prep_figs):
            with col:
                st.image(str(fig_path), caption=fig_path.name, width="stretch")

# =====================================================================
# TAB 3: HUẤN LUYỆN 5-FOLD CV & FEATURE IMPORTANCE
# =====================================================================
with tab_train:
    st.subheader("Tối ưu siêu tham số Random Forest (Stratified 5-Fold CV) & Feature Importance")

    if rf_cv_df is not None:
        c_cv1, c_cv2 = st.columns(2, gap="large")
        with c_cv1:
            st.plotly_chart(plot_cv_stage1_ig(rf_cv_df), width="stretch")
        with c_cv2:
            st.plotly_chart(plot_cv_stage2_tuning(rf_cv_df), width="stretch")

        with st.expander("Xem bảng nhật ký đầy đủ Stratified 5-Fold CV (`models/rf_cv_results.csv`)", expanded=False):
            st.dataframe(rf_cv_df, width="stretch", hide_index=True)
    else:
        st.warning("Chưa tìm thấy `models/rf_cv_results.csv`.")

    st.markdown("---")
    st.markdown("#### Tầm quan trọng đặc trưng (Gini Feature Importance từ `rf_model.joblib`)")
    predictor = get_predictor()
    c_imp1, c_imp2 = st.columns([0.9, 1.3], gap="large")
    with c_imp1:
        st.plotly_chart(
            plot_feature_importance_by_block(predictor.artifacts.model, predictor.artifacts.selector),
            width="stretch",
        )
    with c_imp2:
        top_n_feat = st.slider("Số đặc trưng hiển thị (Top-N)", min_value=10, max_value=30, value=20, step=5)
        st.plotly_chart(
            plot_top_features_importance(
                predictor.artifacts.model,
                predictor.artifacts.selector,
                top_n=top_n_feat,
            ),
            width="stretch",
        )

# =====================================================================
# TAB 4: ĐỐI CHỨNG MÔ HÌNH & BÁO CÁO (model_metrics.json + reports/)
# =====================================================================
with tab_compare:
    st.subheader("Đối chứng mô hình & Ablation Study (`models/model_metrics.json` & `reports/`)")

    if model_metrics is not None:
        st.success(f"Đã tự động nạp kết quả đối chứng từ `{MODEL_METRICS_PATH.relative_to(PROJECT_ROOT)}`.")

        headline_cards: list[tuple[str, str, str]] = []
        if "main_model" in model_metrics:
            headline_cards.append(("Mô hình tốt nhất", str(model_metrics["main_model"]), f"{model_metrics.get('n_classes', 200)} loài chim"))
        if "top1_acc" in model_metrics and "top3_acc" in model_metrics:
            headline_cards.append(
                (
                    "Top-1 / Top-3 (Test)",
                    f"{float(model_metrics['top1_acc']) * 100:.2f}% / {float(model_metrics['top3_acc']) * 100:.2f}%",
                    f"Trên {int(model_metrics.get('n_test', 2358)):,} ảnh kiểm thử",
                )
            )
        if "macro_f1" in model_metrics:
            headline_cards.append(("Macro F1-score", f"{float(model_metrics['macro_f1']) * 100:.2f}%", "Trung bình 200 loài"))
        if "same_group_error_rate" in model_metrics:
            headline_cards.append(
                (
                    "Nhầm trong cùng họ chim",
                    f"{float(model_metrics['same_group_error_rate']) * 100:.2f}%",
                    "Tỷ lệ lỗi cùng nhóm loài (Gull, Warbler...)",
                )
            )
        if headline_cards:
            render_stat_grid(headline_cards)

        comp_payload: Any = (
            model_metrics.get("model_comparison")
            or model_metrics.get("models")
            or model_metrics.get("comparison")
        )
        ablation_payload: Any = (
            model_metrics.get("ablation_study")
            or model_metrics.get("ablation")
            or model_metrics.get("feature_ablation")
        )

        fig_comp = plot_model_comparison(comp_payload)
        fig_ablation = plot_ablation_study(ablation_payload)

        if fig_comp is not None:
            st.plotly_chart(fig_comp, width="stretch")
        if fig_ablation is not None:
            st.plotly_chart(fig_ablation, width="stretch")

        with st.expander("Xem nguyên văn JSON `models/model_metrics.json`", expanded=(fig_comp is None and fig_ablation is None)):
            st.json(model_metrics)
    else:
        st.info(
            "**Tệp `models/model_metrics.json` chưa có trong thư mục `models/`.** "
            "Khi Thành viên 4 (Đăng) chạy `scripts/run_experiments.py` và xuất `models/model_metrics.json`, "
            "trang này sẽ tự động đọc và hiển thị biểu đồ đối chứng **Random Forest vs Decision Tree vs k-NN** "
            "(trước & sau IG) cùng **Ablation Study (HSV / HOG / LBP / HSV+HOG+LBP)**."
        )
        if rf_summary:
            st.markdown("#### Kết quả chuẩn của mô hình chính Random Forest (đã có sẵn)")
            cv_m = rf_summary.get("best_cv_metrics", {})
            te_m = rf_summary.get("test_sanity_metrics") or {}
            baseline_tbl = pd.DataFrame(
                [
                    (
                        "Random Forest + IG (k=1,100) — Stratified 5-Fold CV",
                        f"{cv_m.get('top1_acc_mean', 0)*100:.2f}% ± {cv_m.get('top1_acc_std', 0)*100:.2f}%",
                        f"{cv_m.get('top3_acc_mean', 0)*100:.2f}% ± {cv_m.get('top3_acc_std', 0)*100:.2f}%",
                        f"{cv_m.get('macro_f1_mean', 0)*100:.2f}% ± {cv_m.get('macro_f1_std', 0)*100:.2f}%",
                    ),
                    (
                        "Random Forest + IG (k=1,100) — Tập Test (2,358 ảnh)",
                        f"{te_m.get('top1_acc', 0)*100:.2f}%",
                        f"{te_m.get('top3_acc', 0)*100:.2f}%",
                        f"{te_m.get('macro_f1', 0)*100:.2f}%",
                    ),
                ],
                columns=["Thiết lập đánh giá", "Top-1 Accuracy", "Top-3 Accuracy", "Macro F1-score"],
            )
            st.dataframe(baseline_tbl, width="stretch", hide_index=True)

        with st.expander("Cấu trúc JSON gợi ý cho `models/model_metrics.json` để Web tự nạp"):
            st.code(
                """{
  "model_comparison": [
    {"name": "Decision Tree (Raw)", "top1_acc": 0.08, "top3_acc": 0.14, "macro_f1": 0.07},
    {"name": "k-NN (IG 1100)", "top1_acc": 0.15, "top3_acc": 0.27, "macro_f1": 0.13},
    {"name": "Random Forest (IG 1100)", "top1_acc": 0.2740, "top3_acc": 0.4394, "macro_f1": 0.2539}
  ],
  "ablation_study": [
    {"name": "HSV (512)", "top1_acc": 0.19, "top3_acc": 0.33, "macro_f1": 0.17},
    {"name": "HOG (1764)", "top1_acc": 0.10, "top3_acc": 0.18, "macro_f1": 0.09},
    {"name": "LBP (40)", "top1_acc": 0.06, "top3_acc": 0.12, "macro_f1": 0.05},
    {"name": "HSV + HOG + LBP (IG 1100)", "top1_acc": 0.2740, "top3_acc": 0.4394, "macro_f1": 0.2539}
  ]
}""",
                language="json",
            )

    st.markdown("---")
    st.markdown("#### Thư viện biểu đồ & bảng báo cáo trong `reports/`")
    c_rep1, c_rep2 = st.columns([1.15, 0.85], gap="large")
    with c_rep1:
        st.markdown("**Hình ảnh trong `reports/figures/`**")
        if not report_figures:
            st.caption("Chưa có hình ảnh nào trong `reports/figures/`.")
        else:
            selected_fig = st.selectbox(
                "Chọn biểu đồ để xem kích thước lớn",
                options=report_figures,
                format_func=lambda p: p.name,
            )
            st.image(str(selected_fig), caption=f"reports/figures/{selected_fig.name}", width="stretch")

    with c_rep2:
        st.markdown("**Bảng số liệu CSV trong `reports/tables/`**")
        if not report_tables:
            st.caption("Chưa có bảng CSV nào trong `reports/tables/`.")
        else:
            selected_tbl = st.selectbox(
                "Chọn bảng CSV để xem",
                options=report_tables,
                format_func=lambda p: p.name,
            )
            tbl_df = load_csv_if_exists(str(selected_tbl))
            if tbl_df is not None:
                st.dataframe(tbl_df, width="stretch", height=340, hide_index=True)

# =====================================================================
# TAB 5: ĐÁNH GIÁ, HIỆU CHUẨN XÁC SUẤT & PHÂN TÍCH LỖI (TẬP TEST)
# =====================================================================
with tab_error:
    st.subheader("Đánh giá trực tiếp Random Forest & Phân tích lỗi trên 2,358 ảnh Test")
    eval_res = evaluate_rf_on_test_set()
    if eval_res is None:
        st.warning(
            "Không tìm thấy `data/features/X_test.npy` và `y_test.npy` để tính phân tích lỗi chi tiết."
        )
    else:
        render_stat_grid(
            [
                ("Top-1 Accuracy (Test)", f"{eval_res['top1_acc'] * 100:.2f}%", f"{eval_res['n_test']:,} ảnh · gấp {eval_res['top1_acc']/0.005:.1f}× ngẫu nhiên"),
                ("Top-3 Accuracy (Test)", f"{eval_res['top3_acc'] * 100:.2f}%", "Đúng loài trong Top-3 ứng viên"),
                ("Macro F1-score (Test)", f"{eval_res['macro_f1'] * 100:.2f}%", "Trung bình công bằng 200 loài"),
                ("Weighted F1-score (Test)", f"{eval_res['weighted_f1'] * 100:.2f}%", "Có trọng số theo số mẫu"),
            ]
        )

        # Kiểm chứng hiệu chuẩn xác suất OOB Temperature Scaling
        st.markdown("#### Kiểm chứng hiệu chuẩn xác suất Random Forest (OOB Temperature Scaling)")
        ece_ratio = (
            eval_res["ece_raw"] / eval_res["ece_cal"]
            if eval_res["ece_cal"] > 1e-9
            else 1.0
        )
        render_stat_grid(
            [
                ("Hệ số nhiệt độ (OOB Train)", f"T = {eval_res['temperature']:.4f}", "Fit riêng trên 9,429 mẫu Train"),
                ("Sai số ECE trước hiệu chuẩn", f"{eval_res['ece_raw'] * 100:.2f}%", f"Phiếu RF TB: {eval_res['mean_top1_prob_raw'] * 100:.2f}%"),
                ("Sai số ECE sau hiệu chuẩn", f"{eval_res['ece_cal'] * 100:.2f}%", f"Giảm {ece_ratio:.1f}× · Xác suất TB: {eval_res['mean_top1_prob_cal'] * 100:.2f}%"),
                ("Số lớp nhận phiếu TB", f"{eval_res['avg_nonzero_classes']:.1f} / 200", "Nguyên nhân phiếu thô bị dàn mỏng"),
            ]
        )
        st.plotly_chart(
            plot_reliability_diagram(
                eval_res["reliability_raw_df"],
                eval_res["reliability_cal_df"],
                ece_raw=eval_res["ece_raw"],
                ece_cal=eval_res["ece_cal"],
                temperature=eval_res["temperature"],
            ),
            width="stretch",
        )
        st.caption(
            f"Multi-class Brier Score trên tập Test giảm từ `{eval_res['brier_raw']:.4f}` xuống `{eval_res['brier_cal']:.4f}` "
            "trong khi giữ nguyên 100% nhãn dự đoán Top-1 và Top-3 của mô hình Random Forest."
        )

        st.markdown("---")
        per_class_df: pd.DataFrame = eval_res["per_class_df"]
        confused_pairs_df: pd.DataFrame = eval_res["confused_pairs_df"]

        c_ext1, c_ext2 = st.columns(2, gap="large")
        with c_ext1:
            st.plotly_chart(plot_per_class_extremes(per_class_df, mode="best", top_n=12), width="stretch")
        with c_ext2:
            st.plotly_chart(plot_per_class_extremes(per_class_df, mode="worst", top_n=12), width="stretch")

        st.markdown("---")
        st.markdown("#### Các cặp loài chim dễ bị mô hình nhầm lẫn nhất")
        c_pair1, c_pair2 = st.columns([1.25, 0.95], gap="large")
        with c_pair1:
            st.plotly_chart(plot_confusion_top_pairs(confused_pairs_df, top_n=15), width="stretch")
        with c_pair2:
            st.dataframe(
                confused_pairs_df.head(20)[
                    ["true_species", "pred_species", "count", "error_rate_pct"]
                ].rename(
                    columns={
                        "true_species": "Loài thực tế",
                        "pred_species": "Loài bị nhầm thành",
                        "count": "Số ảnh nhầm",
                        "error_rate_pct": "Tỷ lệ (%)",
                    }
                ),
                width="stretch",
                height=420,
                hide_index=True,
            )

        st.markdown("---")
        st.markdown("#### Ma trận nhầm lẫn tương tác (Confusion Matrix theo nhóm họ chim)")
        cm = eval_res["cm"]
        classes = eval_res["classes"]
        predictor = get_predictor()
        label_map = predictor.artifacts.label_map

        family_groups: dict[str, list[int]] = {}
        for idx, cid in enumerate(classes):
            name = label_map.get(int(cid), "")
            if name:
                last_word = name.split()[-1]
                family_groups.setdefault(last_word, []).append(idx)

        valid_families = sorted(
            [fam for fam, idxs in family_groups.items() if len(idxs) >= 4],
            key=lambda f: (-len(family_groups[f]), f),
        )
        cm_mode = st.radio(
            "Chế độ chọn nhóm loài cho Confusion Matrix",
            options=["Theo họ chim (nhiều loài giống nhau)", "Top-15 loài có nhiều lỗi nhầm nhất"],
            horizontal=True,
        )

        if cm_mode == "Theo họ chim (nhiều loài giống nhau)" and valid_families:
            chosen_family = st.selectbox(
                "Chọn họ chim (số loài trong ngoặc)",
                options=valid_families,
                format_func=lambda f: f"{f} ({len(family_groups[f])} loài)",
            )
            sel_indices = family_groups[chosen_family][:25]
            st.plotly_chart(
                plot_confusion_heatmap(
                    cm,
                    classes,
                    label_map,
                    sel_indices,
                    title=f"Ma trận nhầm lẫn nội bộ họ {chosen_family} ({len(sel_indices)} loài)",
                ),
                width="stretch",
            )
        else:
            errors_per_class = cm.sum(axis=1) - np.diag(cm)
            sel_indices = np.argsort(-errors_per_class)[:15].tolist()
            st.plotly_chart(
                plot_confusion_heatmap(
                    cm,
                    classes,
                    label_map,
                    sel_indices,
                    title="Ma trận nhầm lẫn Top-15 loài có nhiều lỗi phân loại nhất",
                ),
                width="stretch",
            )
