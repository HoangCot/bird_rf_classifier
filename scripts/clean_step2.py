# # Kiểm tra toàn vẹn và chuẩn hóa ảnh kênh màu xám
# ## Tổng ảnh sau bước 1: 11787 ảnh
# ## Ảnh kênh màu xám: 8 ảnh
# ## Ảnh bốn kênh RGBA: 0 ảnh
# ## Ảnh lỗi: 0 ảnh

## -> Trỏ các ảnh 1 kênh xám sang ảnh đã được chuyển sang kênh màu rgb 

import hashlib
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageFile, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = False

IMAGES_DIR = Path("dataset/CUB_200_2011/images")
META_DIR = Path("data/metadata")
STEP1_CSV = META_DIR / "step1_clean.csv"


def calc_md5(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def read_cv2_unchanged(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def verify_and_inspect(path: Path):
    if not path.is_file():
        return None, "missing_file"

    try:
        with Image.open(path) as im:
            im.verify()
    except (UnidentifiedImageError, OSError) as e:
        return None, f"pil_verify: {e}"

    try:
        with Image.open(path) as im:
            im.load()
            pw, ph = im.size
            mode = im.mode
    except (UnidentifiedImageError, OSError) as e:
        return None, f"pil_load: {e}"

    try:
        cv_img = read_cv2_unchanged(path)
    except cv2.error as e:
        return None, f"cv2_error: {e}"

    if cv_img is None or cv_img.size == 0:
        return None, "cv2_none_or_empty"

    ch, cw = cv_img.shape[:2]
    if cw <= 0 or ch <= 0 or pw <= 0 or ph <= 0:
        return None, f"invalid_size_{cw}x{ch}"

    channels = 1 if cv_img.ndim == 2 else int(cv_img.shape[2])
    return {
        "width": pw,
        "height": ph,
        "mode": mode,
        "channels": channels,
    }, None


def main():
    df = pd.read_csv(STEP1_CSV)
    valid_records = []
    corrupt_records = []
    anomaly_records = []

    for row in df.to_dict(orient="records"):
        orig_rel = str(row["rel_path"])
        orig_path = IMAGES_DIR / orig_rel

        info, err = verify_and_inspect(orig_path)
        if err is not None:
            corrupt_records.append({
                "image_id": row["image_id"],
                "rel_path": orig_rel,
                "reason": err,
            })
            continue

        orig_mode = info["mode"]
        orig_channels = info["channels"]
        is_grayscale = (orig_channels == 1) or (orig_mode in ("L", "1"))
        is_rgba = (orig_channels == 4) or (orig_mode in ("RGBA", "LA", "PA"))
        # Lấy ra chiều dài và chiều rộng  của ảnh
        active_rel = orig_rel
        active_info = info
        used_rgb_twin = False
        rgb_status = "not_needed"
        twin_path = None

        if is_grayscale:
            p = Path(orig_rel)
            twin_rel = p.with_name(f"{p.stem}_rgb.jpg").as_posix()
            twin_path = IMAGES_DIR / twin_rel
            twin_info, twin_err = verify_and_inspect(twin_path)

            if twin_err is not None:
                rgb_status = f"twin_invalid:{twin_err}"
            elif (twin_info["width"], twin_info["height"]) != (info["width"], info["height"]):
                rgb_status = f"twin_size_mismatch:{twin_info['width']}x{twin_info['height']}"
            elif twin_info["mode"] != "RGB" or twin_info["channels"] != 3:
                rgb_status = f"twin_not_rgb:{twin_info['mode']}/{twin_info['channels']}ch"
            else:
                active_rel = twin_rel
                active_info = twin_info
                used_rgb_twin = True
                rgb_status = "redirected"

        record = {
            **row,
            "rel_path": active_rel,
            "orig_rel_path": orig_rel,
            "width": active_info["width"],
            "height": active_info["height"],
            "orig_mode": orig_mode,
            "orig_channels": orig_channels,
            "active_mode": active_info["mode"],
            "active_channels": active_info["channels"],
            "is_grayscale": bool(is_grayscale),
            "is_rgba": bool(is_rgba),
            "used_rgb_twin": bool(used_rgb_twin),
            "rgb_status": rgb_status,
        }

        if used_rgb_twin and twin_path is not None:
            if "file_name" in record:
                record["file_name"] = twin_path.name
            if "file_size" in record:
                record["file_size"] = twin_path.stat().st_size
            if "md5" in record:
                record["md5"] = calc_md5(twin_path)

        valid_records.append(record)

        if is_grayscale or is_rgba or orig_channels != 3 or orig_mode != "RGB":
            anomaly_records.append({
                "image_id": row["image_id"],
                "orig_rel_path": orig_rel,
                "active_rel_path": active_rel,
                "class_name": row["class_name"],
                "width": active_info["width"],
                "height": active_info["height"],
                "orig_mode": orig_mode,
                "orig_channels": orig_channels,
                "active_mode": active_info["mode"],
                "active_channels": active_info["channels"],
                "is_grayscale": bool(is_grayscale),
                "is_rgba": bool(is_rgba),
                "used_rgb_twin": bool(used_rgb_twin),
                "rgb_status": rgb_status,
            })

    clean_df = pd.DataFrame(valid_records)
    corrupt_df = pd.DataFrame(corrupt_records, columns=["image_id", "rel_path", "reason"])
    anomaly_df = pd.DataFrame(
        anomaly_records,
        columns=[
            "image_id",
            "orig_rel_path",
            "active_rel_path",
            "class_name",
            "width",
            "height",
            "orig_mode",
            "orig_channels",
            "active_mode",
            "active_channels",
            "is_grayscale",
            "is_rgba",
            "used_rgb_twin",
            "rgb_status",
        ],
    )

    assert clean_df["image_id"].is_unique, "Bi trung image_id"
    assert clean_df["rel_path"].is_unique, "Bi trung rel_path"

    clean_df.to_csv(META_DIR / "step2_clean.csv", index=False)
    corrupt_df.to_csv(META_DIR / "step2_corrupt_files.csv", index=False)
    anomaly_df.to_csv(META_DIR / "step2_channel_anomalies.csv", index=False)

    stats_df = (
        clean_df.groupby(["class_id", "class_name"], as_index=False)
        .agg(
            total_images=("image_id", "count"),
            grayscale_count=("is_grayscale", lambda s: int(s.sum())),
            redirected_to_rgb_count=("used_rgb_twin", lambda s: int(s.sum())),
            rgba_count=("is_rgba", lambda s: int(s.sum())),
            non_rgb_active_count=("active_mode", lambda s: int((s != "RGB").sum())),
        )
        .sort_values("class_id")
    )
    stats_df.to_csv(META_DIR / "dataset_stats.csv", index=False)

    print(f"Tong anh tu Buoc 1: {len(df)}")
    print(f"Anh hop le sau Buoc 2: {len(clean_df)}")
    print(f"So image_id duy nhat: {clean_df['image_id'].nunique()}")
    print(f"So rel_path duy nhat: {clean_df['rel_path'].nunique()}")
    print(f"Anh loi bi loai: {len(corrupt_df)}")
    if not corrupt_df.empty:
        print(corrupt_df.to_string(index=False))

    print(f"Anh goc xam (is_grayscale=True): {int(clean_df['is_grayscale'].sum())}")
    print(f"Da tro sang *_rgb.jpg (used_rgb_twin=True): {int(clean_df['used_rgb_twin'].sum())}")
    print(f"Anh 4 kenh (is_rgba=True): {int(clean_df['is_rgba'].sum())}")
    print(
        "Anh active chua phai RGB 3 kenh: "
        f"{int(((clean_df['active_mode'] != 'RGB') | (clean_df['active_channels'] != 3)).sum())}"
    )
    if not anomaly_df.empty:
        print(
            anomaly_df[
                ["image_id", "orig_rel_path", "active_rel_path", "orig_mode", "active_mode", "rgb_status"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()





## Code so sánh ảnh 1 kênh xám với ảnh được chuyển sang rgb
# from pathlib import Path
# import numpy as np
# import pandas as pd
# from PIL import Image

# IMAGES_DIR = Path("dataset/CUB_200_2011/images")
# anomalies = pd.read_csv("data/metadata/step2_channel_anomalies.csv")
# gray_df = anomalies[anomalies["is_grayscale"]]

# print(f"So anh xam: {len(gray_df)}")
# for row in gray_df.itertuples(index=False):
#     orig_path = IMAGES_DIR / row.rel_path
#     rgb_path = orig_path.with_name(f"{orig_path.stem}_rgb.jpg")

#     if not rgb_path.is_file():
#         print(f"THIEU RGB: {row.rel_path}")
#         continue

#     with Image.open(orig_path) as im_o, Image.open(rgb_path) as im_r:
#         o_size, o_mode = im_o.size, im_o.mode
#         r_size, r_mode = im_r.size, im_r.mode
#         o_arr = np.asarray(im_o.convert("RGB"), dtype=np.int16)
#         r_arr = np.asarray(im_r.convert("RGB"), dtype=np.int16)

#     if o_size != r_size:
#         print(f"LECH SIZE: {row.rel_path} | {o_size} != {r_size}")
#         continue

#     mae = float(np.mean(np.abs(o_arr - r_arr)))
#     rg_diff = int(np.max(np.abs(r_arr[:, :, 0] - r_arr[:, :, 1])))
#     rb_diff = int(np.max(np.abs(r_arr[:, :, 0] - r_arr[:, :, 2])))
#     print(
#         f"{row.rel_path} | {o_mode}->{r_mode} | size={o_size} "
#         f"| MAE={mae:.2f} | max|R-G|={rg_diff} max|R-B|={rb_diff}"
#     )
