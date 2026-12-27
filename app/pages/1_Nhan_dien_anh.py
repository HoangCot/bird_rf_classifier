"""Trang 1: Nhận diện loài chim — tải ảnh, cắt khung ROI, dự đoán Top-3 & thông tin loài."""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR.parent
for _p in (str(PROJECT_ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from components.charts import plot_top_k_predictions
from components.image_cropper import draw_bbox_overlay, render_image_cropper
from components.loader import (
    PROCESSED_DIR,
    PROJECT_TITLE_VN,
    get_predictor,
    inject_custom_css,
    list_available_test_samples,
    render_sidebar_nav,
    render_stat_grid,
)
from src.predict import (
    PredictionItem,
    PredictionResult,
    STATUS_PRECOMPUTED,
    classify_confidence_level,
)

st.set_page_config(
    page_title=f"Nhận diện loài chim — {PROJECT_TITLE_VN}",
    page_icon="🔍",
    layout="wide",
)

inject_custom_css()
render_sidebar_nav("predict")

STATUS_SHORT_VN = {
    "grabcut_ok": ("GrabCut thành công", "Tách nền tự động 3 vòng"),
    "fallback_full_frame": ("Toàn khung ảnh", "Bỏ qua GrabCut, giữ ROI gốc"),
    "fallback_empty_mask": ("Fallback (Mask rỗng)", "Giữ toàn ROI để bảo toàn chim"),
    "fallback_grabcut_error": ("Fallback (Lỗi GrabCut)", "Giữ toàn ROI an toàn"),
    STATUS_PRECOMPUTED: ("Ảnh mẫu tập Test", "128×128 + Mask đã tiền xử lý"),
}


def _bgr_to_rgb_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _render_species_card(item: PredictionItem) -> None:
    """Hiển thị thẻ thông tin chi tiết một loài chim từ bird_info.csv."""
    render_stat_grid(
        [
            ("Mã lớp (class_id)", f"#{item.class_id} / 199", item.raw_class_name or "CUB-200-2011"),
            ("Xác suất hiệu chuẩn", f"{item.calibrated_probability * 100:.2f}%", f"Tỷ trọng Top-K: {item.top_k_share * 100:.1f}%"),
            ("Phiếu bầu thô RF", f"{item.probability * 100:.2f}%", f"Gấp {item.lift_vs_random:.1f}× nền ngẫu nhiên"),
            (
                "Số ảnh huấn luyện + Test",
                f"{item.num_images} ảnh" if item.num_images is not None else "—",
                "Trong bộ CUB-200-2011",
            ),
        ]
    )

    if item.scientific_name:
        st.markdown(f"**Tên khoa học:** *{item.scientific_name}*")
    else:
        st.caption("Tên khoa học: chưa bổ sung trong `data/metadata/bird_info.csv`.")

    if item.top_attributes_scores:
        st.markdown("**Đặc điểm nhận dạng nổi bật (CUB-200 Attributes):**")
        for attr_name, score_pct in item.top_attributes_scores:
            col_lbl, col_bar = st.columns([1.45, 1.0])
            with col_lbl:
                st.markdown(f"`{attr_name}`")
            with col_bar:
                st.progress(
                    min(max(score_pct / 100.0, 0.0), 1.0),
                    text=f"{score_pct:.1f}%",
                )
    elif item.top_attributes:
        pills = "".join(f"<span class='attr-pill'>{html.escape(a)}</span>" for a in item.top_attributes)
        st.markdown(pills, unsafe_allow_html=True)
    else:
        st.caption("Không có mô tả thuộc tính bổ sung cho loài này.")


def _render_prediction_panel(
    result: PredictionResult,
    *,
    chart_key: str,
    original_rgb: Image.Image | None = None,
    ground_truth_name: str | None = None,
    ground_truth_id: int | None = None,
) -> None:
    """Hiển thị toàn bộ kết quả dự đoán Top-K, trực quan hóa tiền xử lý và thông tin loài."""
    top1 = result.top1
    conf_label, conf_tier = classify_confidence_level(
        top1.calibrated_probability,
        top1.lift_vs_random,
    )
    cal_margin_pct = result.calibrated_margin * 100.0
    status_title, status_sub = STATUS_SHORT_VN.get(
        result.preprocess_status, (result.preprocess_status, "")
    )

    gt_badge_html = ""
    if ground_truth_name is not None and ground_truth_id is not None:
        top_ids = [p.class_id for p in result.predictions]
        if top1.class_id == ground_truth_id:
            gt_badge_html = (
                f"<div style='margin-top:0.65rem; color:#0F766E; font-weight:700; font-size:0.86rem;'>"
                f"✓ Khớp chính xác nhãn thật (Top-1): {html.escape(ground_truth_name)} (ID {ground_truth_id})</div>"
            )
        elif ground_truth_id in top_ids:
            rank_hit = top_ids.index(ground_truth_id) + 1
            gt_badge_html = (
                f"<div style='margin-top:0.65rem; color:#0284C7; font-weight:700; font-size:0.86rem;'>"
                f"✓ Nhãn thật nằm trong Top-{result.top_k} (Hạng #{rank_hit}): {html.escape(ground_truth_name)} (ID {ground_truth_id})</div>"
            )
        else:
            gt_badge_html = (
                f"<div style='margin-top:0.65rem; color:#B45309; font-weight:700; font-size:0.86rem;'>"
                f"Nhãn thật của ảnh Test: {html.escape(ground_truth_name)} (ID {ground_truth_id}) — nằm ngoài Top-{result.top_k}</div>"
            )

    st.markdown(
        f"""
        <div class="pred-top1-card">
            <div class="pred-top-header">
                <span class="pred-rank-badge">Dự đoán cao nhất · Hạng #1</span>
                <span class="conf-pill conf-{conf_tier}">{html.escape(conf_label)}</span>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:0.75rem;">
                <div>
                    <div class="pred-species-title">{html.escape(top1.species_name)}</div>
                    <div style="color:#475569; font-size:0.85rem;">
                        Mã lớp: <b>#{top1.class_id}</b> · Cách biệt Hạng #1 – #2: <b>+{cal_margin_pct:.2f}%</b>
                    </div>
                </div>
                <div class="pred-prob-stack">
                    <div class="pred-prob-big">{top1.calibrated_probability * 100:.2f}%</div>
                    <div class="pred-prob-caption">Xác suất đã hiệu chuẩn (T={result.temperature:.3f})</div>
                </div>
            </div>
            <div class="pred-meta-strip">
                <span class="pred-meta-chip">Phiếu 500 cây RF: <b>{top1.probability * 100:.2f}%</b></span>
                <span class="pred-meta-chip">Vượt nền ngẫu nhiên: <b>{top1.lift_vs_random:.1f}×</b> (nền 0.50%)</span>
                <span class="pred-meta-chip">Tỷ trọng trong Top-{result.top_k}: <b>{top1.top_k_share * 100:.1f}%</b></span>
            </div>
            {gt_badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Công tắc chọn chế độ biểu đồ minh bạch
    chart_mode_label = st.radio(
        "Chế độ hiển thị biểu đồ xác suất",
        options=[
            "Xác suất đã hiệu chuẩn (OOB Temperature Scaling)",
            "Tỷ lệ phiếu bầu thô 500 cây Random Forest",
        ],
        horizontal=True,
        key=f"chart_mode_{chart_key}",
    )
    chart_mode = "raw" if "thô" in chart_mode_label else "calibrated"

    fig_topk = plot_top_k_predictions(result.predictions, mode=chart_mode)
    st.plotly_chart(fig_topk, width="stretch")

    # Giải thích ngắn gọn cơ chế 200 lớp của Random Forest
    st.markdown(
        f"""
        <div class="info-callout">
            <b>Vì sao phiếu bầu thô của Random Forest trên 200 loài thường ở mức vài %?</b>
            Trên bài toán phân lớp tinh 200 loài, 500 cây quyết định phân bổ phiếu bầu mềm qua trung bình ~154/200 loài
            (mức đoán ngẫu nhiên chỉ <b>0.50%</b>). Hệ thống áp dụng <b>Hiệu chuẩn xác suất OOB (T = {result.temperature:.4f})</b>
            ước lượng riêng trên tập Train để đưa xác suất về sát độ chính xác thực tế mà <b>giữ nguyên 100% thứ hạng Top-{result.top_k}</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Lưới 4 thẻ thông số tự co giãn (KHÔNG CẮT CHỮ)
    render_stat_grid(
        [
            (
                "Thời gian suy luận",
                f"{result.timings_ms['total']:.1f} ms",
                f"Tiền xử lý {result.timings_ms['preprocess']:.0f} ms · RF {result.timings_ms['predict']:.0f} ms",
            ),
            (
                "Đặc trưng đầu vào RF",
                f"{result.selected_feature_dim:,} / {result.raw_feature_dim:,}",
                "Chọn lọc Information Gain",
            ),
            (
                "Diện tích vùng chim",
                f"{result.foreground_fraction * 100:.1f}%",
                "Tỷ lệ pixel trên mặt nạ 128×128",
            ),
            (
                "Trạng thái tách nền",
                status_title,
                status_sub,
            ),
        ]
    )

    # Trực quan hóa 3 bước tiền xử lý ảnh
    with st.expander("Xem chi tiết các bước tiền xử lý ảnh (ROI → Mặt nạ GrabCut → 128×128)", expanded=True):
        v1, v2, v3 = st.columns(3)
        with v1:
            if original_rgb is not None:
                overlay = draw_bbox_overlay(original_rgb, result.bbox, show_grabcut_margin=True)
                st.image(overlay, caption="1. Khung ROI & vùng nới 10%", width="stretch")
            else:
                st.image(
                    _bgr_to_rgb_pil(result.processed_image_bgr),
                    caption="1. Ảnh đầu vào (đã chuẩn hóa)",
                    width="stretch",
                )
        with v2:
            st.image(
                result.processed_mask,
                caption="2. Mặt nạ nhị phân (255 = chim)",
                width="stretch",
            )
        with v3:
            st.image(
                _bgr_to_rgb_pil(result.processed_image_bgr),
                caption="3. Ảnh 128×128 (Blur + CLAHE)",
                width="stretch",
            )

    # Thông tin loài từ bird_info.csv cho Top-K
    st.markdown(f"#### Thông tin chi tiết Top-{result.top_k} loài ứng viên (`bird_info.csv`)")
    tab_labels = [
        f"#{p.rank} {p.species_name} ({p.calibrated_probability * 100:.1f}%)"
        for p in result.predictions
    ]
    tabs = st.tabs(tab_labels)
    for tab, item in zip(tabs, result.predictions):
        with tab:
            _render_species_card(item)

    # Bảng đối chiếu đầy đủ cả 3 góc nhìn xác suất + nút tải JSON
    summary_df = pd.DataFrame(
        [
            {
                "Hạng": f"#{p.rank}",
                "Mã lớp": p.class_id,
                "Tên loài chim": p.species_name,
                "Xác suất hiệu chuẩn (%)": round(p.calibrated_probability * 100.0, 2),
                "Phiếu RF thô (%)": round(p.probability * 100.0, 2),
                "Vượt ngẫu nhiên": f"{p.lift_vs_random:.1f}×",
                f"Tỷ trọng Top-{result.top_k} (%)": round(p.top_k_share * 100.0, 1),
            }
            for p in result.predictions
        ]
    )
    st.dataframe(summary_df, width="stretch", hide_index=True)

    st.download_button(
        label="Tải kết quả dự đoán (.json)",
        data=json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        file_name=f"bird_prediction_class_{top1.class_id}.json",
        mime="application/json",
    )


# --- Header trang ---
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-badge">Suy luận thời gian thực · Random Forest (500 cây, 200 loài)</div>
        <h1>Nhận diện Loài Chim từ Ảnh</h1>
        <p>
            Đề tài: <b>{PROJECT_TITLE_VN}</b>.<br>
            Tải ảnh chim từ máy tính, khoanh khung vùng chim (ROI) để chạy GrabCut tách nền + trích xuất 2,316 đặc trưng
            <b>HSV + HOG + LBP</b>, lọc <b>Information Gain (1,100 chiều)</b> và nhận kết quả <b>Top-3 loài chim</b>
            kèm xác suất hiệu chuẩn và đặc điểm nhận dạng.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Tùy chọn phụ ở Sidebar ---
with st.sidebar:
    st.markdown("<div class='sidebar-section-label'>Cấu hình suy luận</div>", unsafe_allow_html=True)
    top_k = st.slider("Số lượng loài dự đoán (Top-K)", min_value=3, max_value=5, value=3, step=1)

# --- Chọn nguồn ảnh ---
source_mode = st.radio(
    "Chọn nguồn ảnh đầu vào",
    options=[
        "Tải ảnh từ máy tính (có khung cắt ROI)",
        "Thử nhanh ảnh mẫu từ tập Test (2,358 ảnh CUB-200)",
    ],
    horizontal=True,
)

# --- Chế độ 1: Tải ảnh người dùng + khung cắt ROI ---
if source_mode == "Tải ảnh từ máy tính (có khung cắt ROI)":
    uploaded = st.file_uploader(
        "Tải ảnh chim cần nhận diện (hỗ trợ JPG, JPEG, PNG, BMP, WEBP; tự xử lý ảnh xám & RGBA)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded is None:
        st.info(
            "Hãy tải lên một ảnh chim để mở khung cắt vùng chim (ROI) và chạy dự đoán Top-3. "
            "Nếu bạn chưa có sẵn ảnh chim trên máy, hãy chuyển sang chế độ **Thử nhanh ảnh mẫu từ tập Test** ở phía trên."
        )
    else:
        try:
            raw_bytes = uploaded.getvalue()
            pil_image = Image.open(uploaded).convert("RGB")
        except Exception as exc:
            st.error(f"Không thể đọc tệp ảnh tải lên: {exc}")
            st.stop()

        col_crop, col_result = st.columns([0.96, 1.14], gap="large")
        with col_crop:
            st.subheader("Bước 1: Khoanh vùng chim (ROI)")
            crop_key = f"crop_{uploaded.name}_{len(raw_bytes)}"
            selection = render_image_cropper(pil_image, key_prefix=crop_key)

            with st.expander("Xem trước vùng ROI đã chọn", expanded=False):
                st.image(selection.cropped_pil, caption="Vùng ảnh ROI đã khoanh", width="stretch")

            run_clicked = st.button(
                "Nhận diện loài chim",
                type="primary",
                width="stretch",
            )

        with col_result:
            st.subheader(f"Bước 2: Kết quả dự đoán Top-{top_k}")
            state_key = f"last_pred_{crop_key}"

            if run_clicked:
                with st.spinner("Đang tiền xử lý (GrabCut + CLAHE), trích xuất 2,316 đặc trưng và suy luận Random Forest..."):
                    predictor = get_predictor()
                    pred_result = predictor.predict(
                        raw_bytes,
                        bbox=selection.bbox,
                        top_k=top_k,
                    )
                st.session_state[state_key] = pred_result

            saved_result: PredictionResult | None = st.session_state.get(state_key)
            if saved_result is not None:
                if saved_result.top_k != top_k:
                    saved_result = get_predictor().with_top_k(saved_result, top_k=top_k)
                    st.session_state[state_key] = saved_result
                if saved_result.bbox != selection.bbox:
                    st.info(
                        "Bạn vừa điều chỉnh khung ROI. Nhấn **Nhận diện loài chim** bên trái để cập nhật kết quả theo khung mới."
                    )
                _render_prediction_panel(
                    saved_result,
                    chart_key=crop_key,
                    original_rgb=pil_image,
                )
            else:
                st.info(
                    "Điều chỉnh khung cắt vùng chim ở cột bên trái sao cho ôm sát thân chim, sau đó nhấn "
                    "**Nhận diện loài chim** để chạy pipeline và xem Top-3 loài dự đoán."
                )

# --- Chế độ 2: Thử nhanh ảnh mẫu từ tập Test ---
else:
    samples_df = list_available_test_samples()
    if samples_df.empty:
        st.warning(
            "Không tìm thấy ảnh mẫu trong `data/processed/test/`. "
            "Vui lòng giải nén dữ liệu `data/processed/` hoặc sử dụng chế độ tải ảnh từ máy tính."
        )
    else:
        col_pick, col_res = st.columns([0.92, 1.18], gap="large")
        with col_pick:
            st.subheader("Chọn ảnh mẫu từ tập kiểm thử (Test)")
            species_list = sorted(samples_df["class_name"].unique().tolist())

            c_sel1, c_sel2 = st.columns([1.65, 0.85])
            with c_sel2:
                st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
                if st.button("Chọn ngẫu nhiên", width="stretch"):
                    rand_row = samples_df.sample(n=1).iloc[0]
                    st.session_state["sample_species"] = str(rand_row["class_name"])
                    st.session_state["sample_image_id"] = int(rand_row["image_id"])

            default_species = st.session_state.get("sample_species", species_list[0])
            if default_species not in species_list:
                default_species = species_list[0]

            with c_sel1:
                chosen_species = st.selectbox(
                    "Chọn loài chim (nhãn thật trên tập Test)",
                    options=species_list,
                    index=species_list.index(default_species),
                )

            sub_df = samples_df[samples_df["class_name"] == chosen_species]
            image_ids = sub_df["image_id"].tolist()
            default_img_id = st.session_state.get("sample_image_id", image_ids[0])
            if default_img_id not in image_ids:
                default_img_id = image_ids[0]

            chosen_id = st.selectbox(
                "Chọn mã ảnh (image_id)",
                options=image_ids,
                index=image_ids.index(default_img_id),
            )

            sample_row = sub_df[sub_df["image_id"] == chosen_id].iloc[0]
            img_path = PROCESSED_DIR / "test" / f"{chosen_id}.png"
            mask_path = PROCESSED_DIR / "test" / "masks" / f"{chosen_id}.png"

            img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            mask_gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            p1, p2 = st.columns(2)
            with p1:
                st.image(
                    _bgr_to_rgb_pil(img_bgr),
                    caption=f"Ảnh Test #{chosen_id} (128×128 sau tiền xử lý)",
                    width="stretch",
                )
            with p2:
                st.image(
                    mask_gray,
                    caption="Mặt nạ GrabCut tương ứng",
                    width="stretch",
                )

            st.caption(
                f"Nhãn thật: **{sample_row['class_name']}** (`class_id = {int(sample_row['class_id'])}`) · "
                f"Tệp gốc: `{sample_row['rel_path']}`"
            )
            run_sample = st.button(
                "Chạy suy luận trên ảnh mẫu này",
                type="primary",
                width="stretch",
            )

        with col_res:
            st.subheader(f"Kết quả dự đoán Top-{top_k}")
            sample_state_key = f"sample_pred_{chosen_id}_{top_k}"
            if run_sample or sample_state_key not in st.session_state:
                with st.spinner("Đang trích xuất HSV/HOG/LBP và suy luận bằng Random Forest..."):
                    predictor = get_predictor()
                    pred_res = predictor.predict_from_preprocessed(
                        img_bgr,
                        mask_gray,
                        top_k=top_k,
                    )
                st.session_state[sample_state_key] = pred_res

            _render_prediction_panel(
                st.session_state[sample_state_key],
                chart_key=f"sample_{chosen_id}",
                original_rgb=None,
                ground_truth_name=str(sample_row["class_name"]),
                ground_truth_id=int(sample_row["class_id"]),
            )
