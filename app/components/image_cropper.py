"""Thành phần cắt khung vùng chim (ROI Cropper) cho trang nhận diện ảnh Streamlit.

Hỗ trợ 3 chế độ linh hoạt:
1. Kéo khung trực tiếp trên ảnh (tương tác qua ``streamlit-cropper``).
2. Chỉnh tọa độ chính xác bằng thanh trượt kèm xem trước khung ROI và vùng
   nới 10% dùng cho thuật toán tách nền GrabCut.
3. Dùng toàn bộ ảnh (Full Frame — bỏ qua GrabCut, giữ nguyên ROI gốc).

Lưu ý kỹ thuật: Component trả về tọa độ ``bbox = (x, y, w, h)`` theo hệ quy
chiếu **ảnh gốc** thay vì cắt bỏ ảnh nền trước, nhờ đó ``src/preprocessing.py``
có thể nới vùng làm việc 10% mỗi phía để GrabCut lấy mẫu nền y hệt giai đoạn
huấn luyện trên CUB-200-2011.
"""

from __future__ import annotations

import html
from typing import NamedTuple

from PIL import Image, ImageDraw
import streamlit as st

from src.predict import clamp_bbox
from src.preprocessing import ROI_EXPAND_RATIO

try:
    from streamlit_cropper import st_cropper

    _HAS_ST_CROPPER = True
except ImportError:
    st_cropper = None
    _HAS_ST_CROPPER = False


class CropSelection(NamedTuple):
    """Kết quả chọn vùng chim ROI trên ảnh gốc."""

    bbox: tuple[int, int, int, int]  # (x, y, w, h) trên ảnh gốc
    cropped_pil: Image.Image  # Bản cắt vùng ROI để xem trước
    mode: str
    is_full_frame: bool


def draw_bbox_overlay(
    image_rgb: Image.Image,
    bbox: tuple[int, int, int, int],
    *,
    show_grabcut_margin: bool = True,
) -> Image.Image:
    """Vẽ khung ROI (xanh ngọc) và vùng nới 10% cho GrabCut (vàng cam) lên ảnh."""
    img = image_rgb.convert("RGB").copy()
    width, height = img.size
    x, y, w, h = clamp_bbox(bbox, width=width, height=height)
    x2, y2 = x + w, y + h

    draw = ImageDraw.Draw(img)
    line_w = max(2, min(width, height) // 140)

    is_full = x == 0 and y == 0 and w == width and h == height
    if show_grabcut_margin and not is_full:
        pad_x = max(1, int(round(w * ROI_EXPAND_RATIO)))
        pad_y = max(1, int(round(h * ROI_EXPAND_RATIO)))
        wx1 = max(0, x - pad_x)
        wy1 = max(0, y - pad_y)
        wx2 = min(width - 1, x2 + pad_x)
        wy2 = min(height - 1, y2 + pad_y)
        draw.rectangle([wx1, wy1, wx2, wy2], outline=(245, 158, 11), width=max(1, line_w - 1))

    draw.rectangle(
        [x, y, min(width - 1, x2), min(height - 1, y2)],
        outline=(16, 185, 129),
        width=line_w,
    )
    return img


def _default_centered_coords(
    width: int, height: int, margin_ratio: float = 0.12
) -> tuple[int, int, int, int]:
    """Trả về tọa độ mặc định (xl, xr, yt, yb) cho st_cropper."""
    dx = int(round(width * margin_ratio))
    dy = int(round(height * margin_ratio))
    xl = max(0, min(dx, width - 2))
    xr = max(xl + 1, min(width - dx, width))
    yt = max(0, min(dy, height - 2))
    yb = max(yt + 1, min(height - dy, height))
    return (xl, xr, yt, yb)


def _render_crop_metrics(width: int, height: int, bbox: tuple[int, int, int, int], area_pct: float) -> None:
    x, y, w, h = bbox
    tiles = [
        ("Kích thước ảnh gốc", f"{width} × {height} px", ""),
        ("Tọa độ khung ROI", f"({x}, {y}) · {w} × {h} px", "x, y · rộng × cao"),
        ("Tỷ lệ vùng ROI", f"{area_pct:.1f}%", "So với toàn khung ảnh"),
    ]
    parts = []
    for label, value, sub in tiles:
        sub_html = f"<div class='stat-tile-sub'>{html.escape(sub)}</div>" if sub else ""
        parts.append(
            "<div class='stat-tile'>"
            f"<div class='stat-tile-label'>{html.escape(label)}</div>"
            f"<div class='stat-tile-value'>{html.escape(value)}</div>"
            f"{sub_html}"
            "</div>"
        )
    st.markdown(f"<div class='stat-grid'>{''.join(parts)}</div>", unsafe_allow_html=True)


def render_image_cropper(
    image_pil: Image.Image,
    *,
    key_prefix: str = "bird_cropper",
) -> CropSelection:
    """Hiển thị giao diện chọn vùng chim (ROI) và trả về ``CropSelection``."""
    rgb = image_pil.convert("RGB")
    width, height = rgb.size

    modes = (
        ["Kéo khung trực tiếp", "Chỉnh tọa độ chính xác", "Dùng toàn bộ ảnh"]
        if _HAS_ST_CROPPER
        else ["Chỉnh tọa độ chính xác", "Dùng toàn bộ ảnh"]
    )

    mode = st.radio(
        "Chế độ khoanh vùng chim (ROI)",
        options=modes,
        horizontal=True,
        key=f"{key_prefix}_mode",
        help=(
            "Khoanh khung vừa khít thân chim giúp thuật toán GrabCut tự nới 10% vùng biên "
            "để học nền và tách nền chính xác hơn."
        ),
    )

    if mode == "Kéo khung trực tiếp" and _HAS_ST_CROPPER and st_cropper is not None:
        st.caption(
            "Kéo các góc hoặc di chuyển khung màu xanh ôm sát thân chim. "
            "Hệ thống giữ nguyên ảnh gốc để GrabCut tách nền giống hệt lúc huấn luyện."
        )
        default_coords = _default_centered_coords(width, height, margin_ratio=0.10)
        box_dict = st_cropper(
            rgb,
            realtime_update=True,
            default_coords=default_coords,
            box_color="#10B981",
            aspect_ratio=None,
            return_type="box",
            should_resize_image=True,
            stroke_width=2,
            key=f"{key_prefix}_canvas",
        )
        raw_bbox = (
            box_dict.get("left", 0),
            box_dict.get("top", 0),
            max(1, box_dict.get("width", width)),
            max(1, box_dict.get("height", height)),
        )
        bbox = clamp_bbox(raw_bbox, width=width, height=height)
    elif mode == "Chỉnh tọa độ chính xác":
        default_x1 = int(round(width * 0.10))
        default_x2 = max(default_x1 + 1, int(round(width * 0.90)))
        default_y1 = int(round(height * 0.10))
        default_y2 = max(default_y1 + 1, int(round(height * 0.90)))

        c1, c2 = st.columns(2)
        with c1:
            x_range = st.slider(
                "Tọa độ ngang X (trái → phải, px)",
                min_value=0,
                max_value=width,
                value=(default_x1, default_x2),
                key=f"{key_prefix}_x_slider",
            )
        with c2:
            y_range = st.slider(
                "Tọa độ dọc Y (trên → dưới, px)",
                min_value=0,
                max_value=height,
                value=(default_y1, default_y2),
                key=f"{key_prefix}_y_slider",
            )

        x1, x2 = x_range
        y1, y2 = y_range
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        bbox = clamp_bbox((x1, y1, w, h), width=width, height=height)

        preview_overlay = draw_bbox_overlay(rgb, bbox, show_grabcut_margin=True)
        st.image(
            preview_overlay,
            caption="Khung xanh: ROI đã chọn · Khung vàng: Vùng nới 10% cho GrabCut",
            width="stretch",
        )
    else:
        bbox = (0, 0, width, height)
        st.image(
            rgb,
            caption="Chế độ toàn ảnh (Full Frame — bỏ qua GrabCut, giữ nguyên toàn khung)",
            width="stretch",
        )

    x, y, w, h = bbox
    cropped = rgb.crop((x, y, x + w, y + h))
    is_full = x == 0 and y == 0 and w == width and h == height
    area_pct = (w * h) / float(width * height) * 100.0

    _render_crop_metrics(width, height, bbox, area_pct)

    return CropSelection(
        bbox=bbox,
        cropped_pil=cropped,
        mode=mode,
        is_full_frame=is_full,
    )
