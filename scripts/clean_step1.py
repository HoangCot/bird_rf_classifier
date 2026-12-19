# Làm sạch bước đầu:

## Coi file image.txt là danh sách chuẩn chứa 11.788 ảnh

## Xử lý các file cho là thừa thi tham chiếu tới bảng (là các file được chuyển từ ảnh 1 kênh xám sang rgb)

## Kiểm tra trùng lặp bằng kỹ thuật tính mã băm MD5 để khử trùng lặp


### -> Sau khi check trùng thì còn 11.787 ảnh( trùng 1 ở loại chim:  058.Pigeon_Guillemot)
### -> Lấy thông tin của 2 ảnh trùng lưu ở file: data/metadata/step1_dup_md5.csv
import hashlib
from pathlib import Path
import pandas as pd

ROOT = Path("dataset/CUB_200_2011")
IMAGES_DIR = ROOT / "images"
OUT_DIR = Path("data/metadata")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def calc_md5(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()

images_df = pd.read_csv(ROOT / "images.txt", sep=r"\s+", names=["image_id", "rel_path"])
bboxes_df = pd.read_csv(ROOT / "bounding_boxes.txt", sep=r"\s+", names=["image_id", "x", "y", "w", "h"])
labels_df = pd.read_csv(ROOT / "image_class_labels.txt", sep=r"\s+", names=["image_id", "class_id"])
classes_df = pd.read_csv(ROOT / "classes.txt", sep=r"\s+", names=["class_id", "class_name"])

df = (
    images_df
    .merge(bboxes_df, on="image_id", how="inner")
    .merge(labels_df, on="image_id", how="inner")
    .merge(classes_df, on="class_id", how="inner")
    .sort_values("image_id")
    .reset_index(drop=True)
)

dup_meta_id = int(df["image_id"].duplicated().sum())
dup_meta_path = int(df["rel_path"].duplicated().sum())

disk_files = {
    p.relative_to(IMAGES_DIR).as_posix()
    for p in IMAGES_DIR.rglob("*")
    if p.is_file()
}

txt_files = set(df["rel_path"].astype(str))
extra_files = sorted(disk_files - txt_files)
missing_files = sorted(txt_files - disk_files)

# Đối chiếu từ file txt với thư mục ảnh images
## Nếu thừa file thì các file thừa sẽ được đưa ra csv
pd.DataFrame({"extra_rel_path": extra_files}).to_csv(
    OUT_DIR / "file_Thua.csv", index=False
)
if missing_files:
    df = df[~df["rel_path"].isin(missing_files)].copy()

df = df.drop_duplicates(subset=["image_id"], keep="first")
df = df.drop_duplicates(subset=["rel_path"], keep="first").reset_index(drop=True)

full_paths = [IMAGES_DIR / p for p in df["rel_path"]]
df["file_name"] = [p.name for p in full_paths]
df["file_size"] = [p.stat().st_size for p in full_paths]
df["md5"] = [calc_md5(p) for p in full_paths]

dup_md5_all = df[df.duplicated(subset=["md5"], keep=False)].sort_values(["md5", "image_id"])
dup_md5_all.to_csv(OUT_DIR / "step1_dup_md5.csv", index=False)

same_class_dups = 0
cross_class_dups = 0
drop_ids = set()

for _, group in dup_md5_all.groupby("md5"):
    if group["class_id"].nunique() > 1:
        cross_class_dups += len(group)
        drop_ids.update(group["image_id"].tolist())
    else:
        same_class_dups += len(group) - 1
        drop_ids.update(group["image_id"].iloc[1:].tolist())

clean_df = df[~df["image_id"].isin(drop_ids)].reset_index(drop=True)
clean_df.to_csv(OUT_DIR / "step1_clean.csv", index=False)

dup_size_name = df[df.duplicated(subset=["file_size", "file_name"], keep=False)]

print(f"Số dòng images.txt: {len(images_df)}")
print(f"Trùng metadata -> image_id: {dup_meta_id}, rel_path: {dup_meta_path}")
print(f"File trên đĩa: {len(disk_files)} | File thừa: {len(extra_files)} | File thieu: {len(missing_files)}")
for p in extra_files:
    print(f"  [Bỏ qua] {p}")
print(f"Tổng ảnh trong nhóm trùng MD5: {len(dup_md5_all)}")
print(f"  Cùng loại (giữ 1, loại dư): {same_class_dups}")
print(f"  Khac loại (xung dot nhan, loai het de kiem tra): {cross_class_dups}")
print(f"Trùng (file_size + file_name): {len(dup_size_name)}")
print(f"Số ảnh hợp lệ: {len(clean_df)}")