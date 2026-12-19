# Kẹp biên
## Có 30 ảnh có bbox vượt quá chiều rộng và chiều cao của ảnh -> truyền thẳng tọa độ vào cv2.grabCut() hoặc mảng numpy trong tiền xử lý sẽ bị báo lỗi hoặc cắt lệch.
## -> Xử lý kẹp biên bằng cách ép tọa độ của bounding box không vượt W và H của ảnh: Lấy max và min < W(của ảnh)

from pathlib import Path
import pandas as pd
from PIL import Image

IMAGES_DIR = Path("dataset/CUB_200_2011/images")
META_DIR = Path("data/metadata")
STEP2_CSV = META_DIR / "step2_clean.csv"
MIN_BOX_SIZE = 32


def main():
    df = pd.read_csv(STEP2_CSV)
    valid_records = []
    clamped_records = []
    invalid_records = []

    for row in df.to_dict(orient="records"):
        rel_path = str(row["rel_path"])
        img_path = IMAGES_DIR / rel_path

        with Image.open(img_path) as im:
            W, H = im.size

        x = float(row["x"])
        y = float(row["y"])
        w = float(row["w"])
        h = float(row["h"])

        x1_raw = int(round(x))
        y1_raw = int(round(y))
        x2_raw = int(round(x + w))
        y2_raw = int(round(y + h))

        x1 = max(0, x1_raw)
        y1 = max(0, y1_raw)
        x2 = min(W, x2_raw)
        y2 = min(H, y2_raw)

        w_clean = x2 - x1
        h_clean = y2 - y1
        was_oob_raw = (x < 0) or (y < 0) or (x + w > W) or (y + h > H)
        was_clamped = (x1 != x1_raw) or (y1 != y1_raw) or (x2 != x2_raw) or (y2 != y2_raw)
        is_full_frame = (x1 == 0) and (y1 == 0) and (x2 == W) and (y2 == H)

        if w_clean < MIN_BOX_SIZE or h_clean < MIN_BOX_SIZE:
            invalid_records.append({
                "image_id": row["image_id"],
                "rel_path": rel_path,
                "width": W,
                "height": H,
                "x_raw": x,
                "y_raw": y,
                "w_raw": w,
                "h_raw": h,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "w_clean": w_clean,
                "h_clean": h_clean,
            })
            continue

        if was_oob_raw or was_clamped:
            clamped_records.append({
                "image_id": row["image_id"],
                "rel_path": rel_path,
                "width": W,
                "height": H,
                "x_raw": x,
                "y_raw": y,
                "w_raw": w,
                "h_raw": h,
                "x_plus_w_raw": round(x + w, 2),
                "y_plus_h_raw": round(y + h, 2),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "w_clean": w_clean,
                "h_clean": h_clean,
                "was_oob_raw": bool(was_oob_raw),
                "was_clamped": bool(was_clamped),
                "is_full_frame": bool(is_full_frame),
            })

        valid_records.append({
            **row,
            "width": W,
            "height": H,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "bbox_x": x1,
            "bbox_y": y1,
            "bbox_w": w_clean,
            "bbox_h": h_clean,
            "was_oob_raw": bool(was_oob_raw),
            "was_clamped": bool(was_clamped),
            "is_full_frame": bool(is_full_frame),
        })

    clean_df = pd.DataFrame(valid_records)
    clamped_df = pd.DataFrame(
        clamped_records,
        columns=[
            "image_id", "rel_path", "width", "height",
            "x_raw", "y_raw", "w_raw", "h_raw",
            "x_plus_w_raw", "y_plus_h_raw",
            "x1", "y1", "x2", "y2", "w_clean", "h_clean",
            "was_oob_raw", "was_clamped", "is_full_frame",
        ],
    )
    invalid_df = pd.DataFrame(
        invalid_records,
        columns=[
            "image_id", "rel_path", "width", "height",
            "x_raw", "y_raw", "w_raw", "h_raw",
            "x1", "y1", "x2", "y2", "w_clean", "h_clean",
        ],
    )

    assert (clean_df["x1"] >= 0).all()
    assert (clean_df["y1"] >= 0).all()
    assert (clean_df["x2"] <= clean_df["width"]).all()
    assert (clean_df["y2"] <= clean_df["height"]).all()
    assert (clean_df["bbox_w"] >= MIN_BOX_SIZE).all()
    assert (clean_df["bbox_h"] >= MIN_BOX_SIZE).all()
    assert (clean_df["bbox_w"] == clean_df["x2"] - clean_df["x1"]).all()
    assert (clean_df["bbox_h"] == clean_df["y2"] - clean_df["y1"]).all()

    clean_df.to_csv(META_DIR / "step3_clean.csv", index=False)
    clamped_df.to_csv(META_DIR / "step3_clamped_boxes.csv", index=False)
    invalid_df.to_csv(META_DIR / "step3_invalid_boxes.csv", index=False)

    print(f"Tong anh tu Buoc 2: {len(df)}")
    print(f"Anh hop le sau Buoc 3: {len(clean_df)}")
    print(f"So bbox vuot bien tho (was_oob_raw): {int(clean_df['was_oob_raw'].sum())}")
    print(f"So bbox bi kep bien sau round (was_clamped): {int(clean_df['was_clamped'].sum())}")
    print(f"So bbox cham ca 4 mep anh (is_full_frame): {int(clean_df['is_full_frame'].sum())}")
    print(f"So bbox loi nho hon {MIN_BOX_SIZE}px: {len(invalid_df)}")
    print(f"Khoang bbox_w: {int(clean_df['bbox_w'].min())} - {int(clean_df['bbox_w'].max())}")
    print(f"Khoang bbox_h: {int(clean_df['bbox_h'].min())} - {int(clean_df['bbox_h'].max())}")
    if not clamped_df.empty:
        print(
            clamped_df[
                ["rel_path", "width", "height", "x_raw", "y_raw", "w_raw", "h_raw", "x1", "y1", "x2", "y2", "w_clean", "h_clean"]
            ].head(5).to_string(index=False)
        )


if __name__ == "__main__":
    main()
