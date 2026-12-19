# Khảo sát dataset gốc:
## File ảnh gồm: 11796 ảnh
## Thống kê từ các file txt chỉ có 11788 ảnh
## -> Thừa 8 ảnh trong thư mục ảnh khi tham chiếu tới nhãn
# Lấy ra list các file ảnh thừa -> step1_file_Thua.csv 
# Mỗi loại chim có từ : 41-60 ảnh 
# Có 8 ảnh có cùng một kênh xám(đã chuyển thành kênh màu rgb nên thừa ra 8 ảnh gốc )

from pathlib import Path
import pandas as pd
from PIL import Image, ImageFile, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = False

ROOT = Path("dataset/CUB_200_2011")
IMAGES_DIR = ROOT / "images"

images_df = pd.read_csv(ROOT / "images.txt", sep=r"\s+", names=["image_id", "rel_path"])
bboxes_df = pd.read_csv(ROOT / "bounding_boxes.txt", sep=r"\s+", names=["image_id", "x", "y", "w", "h"])
labels_df = pd.read_csv(ROOT / "image_class_labels.txt", sep=r"\s+", names=["image_id", "class_id"])
classes_df = pd.read_csv(ROOT / "classes.txt", sep=r"\s+", names=["class_id", "class_name"])

df = (
    images_df
    .merge(bboxes_df, on="image_id", how="inner")
    .merge(labels_df, on="image_id", how="inner")
    .merge(classes_df, on="class_id", how="inner")
)

disk_files = {
    p.relative_to(IMAGES_DIR).as_posix()
    for p in IMAGES_DIR.rglob("*")
    if p.is_file()
}
txt_files = set(df["rel_path"].astype(str))
extra_files = sorted(disk_files - txt_files)
missing_files = sorted(txt_files - disk_files)

print(f"File tren dia: {len(disk_files)} | Trong images.txt: {len(txt_files)}")
print(f"File thua: {len(extra_files)} | File thieu: {len(missing_files)}")
if extra_files:
    print("Danh sach file thừa:", extra_files)

header_errors = []
decode_errors = []
grayscale_files = []
other_mode_files = []
widths, heights = [], []
oob_boxes = []
small_boxes = []

for row in df.itertuples(index=False):
    img_path = IMAGES_DIR / row.rel_path
    if not img_path.is_file():
        continue

    try:
        with Image.open(img_path) as img:
            img.verify()
    except (UnidentifiedImageError, OSError) as e:
        header_errors.append((row.rel_path, str(e)))
        continue

    try:
        with Image.open(img_path) as img:
            img.load()
            W, H = img.size
            mode = img.mode
    except (UnidentifiedImageError, OSError) as e:
        decode_errors.append((row.rel_path, str(e)))
        continue

    widths.append(W)
    heights.append(H)

    if mode in ("L", "1", "P"):
        grayscale_files.append((row.rel_path, mode))
    elif mode != "RGB":
        other_mode_files.append((row.rel_path, mode))

    if row.x < 0 or row.y < 0 or (row.x + row.w) > W or (row.y + row.h) > H:
        oob_boxes.append((row.rel_path, W, H, row.x, row.y, row.w, row.h))

    if row.w < 32 or row.h < 32:
        small_boxes.append((row.rel_path, row.w, row.h))

print(f"Loi header: {len(header_errors)}")
print(f"Loi giai ma pixel: {len(decode_errors)}")
print(f"Anh xam 1 kenh / indexed: {len(grayscale_files)}")
for path, mode in grayscale_files:
    print(f"  {path} ({mode})")
print(f"Anh mode khac RGB/L/1/P: {len(other_mode_files)}")
print(f"Kich thuoc rong: {min(widths)} - {max(widths)} px")
print(f"Kich thuoc cao: {min(heights)} - {max(heights)} px")
print(f"Bbox vuot bien: {len(oob_boxes)}")
for rel, W, H, x, y, w, h in oob_boxes[:5]:
    print(f"  {rel}: {W}x{H} bbox=({x}, {y}, {w}, {h}) -> x+w={x+w}, y+h={y+h}")
print(f"Bbox nho hon 32px: {len(small_boxes)}")

class_counts = (
    df.groupby("class_name")["image_id"]
    .count()
    .sort_values(ascending=True)
)
under_55 = class_counts[class_counts < 55]

print(f"So anh moi loai: {class_counts.min()} - {class_counts.max()}")
print(f"So loai duoi 55 anh: {len(under_55)}")
print(under_55.to_string())

out_csv = Path("data/metadata/dataset_stats.csv")
out_csv.parent.mkdir(parents=True, exist_ok=True)
class_counts.rename("count").to_csv(out_csv)

df.to_csv("data/metadata/cub_merged.csv", index=False)
