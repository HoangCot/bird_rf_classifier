# Thống kê
## Tổng ảnh sạch 11787 ảnh được lưu ở  data/metadata/splits.csv 
## Loại bỏ 1 ảnh trùng MD5 (2 ảnh giống được lưu ở data/metadata/step1_dup_md5.csv)
## Ảnh hỏng: 0 ảnh
## Xử lý Bounding box 30 ảnh có Bbox lớn hơn giá trị chiều dài và rộng của ảnh thực tế ( 30 ảnh lỗi nằm ở: data/metadata/step3_clamped_boxes.csv)

## Chia 80/20: số ảnh train(9429), số ảnh test(2358) 
# 5 loài ít ảnh nhất:
#  class_id        class_name  clean_images  train_count  test_count
#         5      Least Auklet            41           33           8
#         4    Crested Auklet            44           35           9
#        17   Spotted Catbird            45           36           9
#         7 Rhinoceros Auklet            48           39           9
#       104    Whip poor Will            49           39          10
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path("dataset/CUB_200_2011")
META_DIR = Path("data/metadata")
STEP4_CSV = META_DIR / "step4_clean.csv"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_id_set(csv_path: Path) -> set[int]:
    if not csv_path.is_file():
        return set()
    df = pd.read_csv(csv_path)
    if df.empty or "image_id" not in df.columns:
        return set()
    return set(df["image_id"].astype(int))


def main():
    META_DIR.mkdir(parents=True, exist_ok=True)

    labels_df = pd.read_csv(
        ROOT / "image_class_labels.txt",
        sep=r"\s+",
        names=["image_id", "orig_class_id"],
    )
    labels_df["image_id"] = labels_df["image_id"].astype(int)
    labels_df["orig_class_id"] = labels_df["orig_class_id"].astype(int)
    labels_df["class_id"] = labels_df["orig_class_id"] - 1

    step4_df = pd.read_csv(STEP4_CSV)
    step4_df["image_id"] = step4_df["image_id"].astype(int)
    step4_df["class_id"] = step4_df["class_id"].astype(int)

    assert step4_df["image_id"].is_unique, "step4_clean.csv co image_id trung"
    assert step4_df["rel_path"].is_unique, "step4_clean.csv co rel_path trung"
    assert set(step4_df["class_id"]) == set(range(200)), "Thieu lop trong khoang 0..199"

    clean_ids = set(step4_df["image_id"])
    raw_ids = set(labels_df["image_id"])
    dropped_ids = raw_ids - clean_ids

    dup_log_ids = load_id_set(META_DIR / "step1_dup_md5.csv")
    corrupt_ids = load_id_set(META_DIR / "step2_corrupt_files.csv")
    invalid_bbox_ids = load_id_set(META_DIR / "step3_invalid_boxes.csv")

    dropped_dup = dropped_ids & dup_log_ids
    dropped_corrupt = (dropped_ids - dropped_dup) & corrupt_ids
    dropped_invalid_bbox = (dropped_ids - dropped_dup - dropped_corrupt) & invalid_bbox_ids
    dropped_other = dropped_ids - (dropped_dup | dropped_corrupt | dropped_invalid_bbox)

    train_idx, test_idx = train_test_split(
        step4_df.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=step4_df["class_id"],
    )

    splits_df = step4_df.copy()
    splits_df["split"] = ""
    splits_df.loc[train_idx, "split"] = "train"
    splits_df.loc[test_idx, "split"] = "test"
    splits_df = splits_df.sort_values("image_id").reset_index(drop=True)

    train_df = splits_df[splits_df["split"] == "train"]
    test_df = splits_df[splits_df["split"] == "test"]

    assert splits_df["split"].isin(["train", "test"]).all()
    assert train_df["class_id"].nunique() == 200
    assert test_df["class_id"].nunique() == 200
    assert set(train_df["image_id"]).isdisjoint(set(test_df["image_id"]))
    assert set(train_df["rel_path"]).isdisjoint(set(test_df["rel_path"]))
    if "md5" in splits_df.columns:
        assert set(train_df["md5"].dropna()).isdisjoint(set(test_df["md5"].dropna())), (
            "Phat hien ro ri anh trung MD5 giua Train va Test"
        )

    split_cols = [
        "image_id",
        "rel_path",
        "orig_rel_path",
        "class_id",
        "orig_class_id",
        "class_name",
        "raw_class_name",
        "width",
        "height",
        "bbox_x",
        "bbox_y",
        "bbox_w",
        "bbox_h",
        "is_grayscale",
        "used_rgb_twin",
        "is_full_frame",
        "was_oob_raw",
        "was_clamped",
        "split",
    ]
    missing_cols = [c for c in split_cols if c not in splits_df.columns]
    assert not missing_cols, f"Thieu cot trong step4_clean.csv: {missing_cols}"

    splits_df[split_cols].to_csv(META_DIR / "splits.csv", index=False, encoding="utf-8")

    labels_df["is_dropped_dup"] = labels_df["image_id"].isin(dropped_dup)
    labels_df["is_corrupt"] = labels_df["image_id"].isin(dropped_corrupt)
    labels_df["is_invalid_bbox"] = labels_df["image_id"].isin(dropped_invalid_bbox)
    labels_df["is_dropped_other"] = labels_df["image_id"].isin(dropped_other)

    raw_stats = labels_df.groupby(["class_id", "orig_class_id"], as_index=False).agg(
        orig_images=("image_id", "count"),
        dup_md5_dropped=("is_dropped_dup", lambda s: int(s.sum())),
        corrupt_images=("is_corrupt", lambda s: int(s.sum())),
        invalid_bbox_images=("is_invalid_bbox", lambda s: int(s.sum())),
        other_dropped=("is_dropped_other", lambda s: int(s.sum())),
    )

    clean_stats = splits_df.groupby("class_id", as_index=False).agg(
        class_name=("class_name", "first"),
        raw_class_name=("raw_class_name", "first"),
        clean_images=("image_id", "count"),
        grayscale_count=("is_grayscale", lambda s: int(s.astype(bool).sum())),
        redirected_rgb_count=("used_rgb_twin", lambda s: int(s.astype(bool).sum())),
        bbox_oob_raw_count=("was_oob_raw", lambda s: int(s.astype(bool).sum())),
        bbox_clamped_count=("was_clamped", lambda s: int(s.astype(bool).sum())),
        full_frame_bbox_count=("is_full_frame", lambda s: int(s.astype(bool).sum())),
        train_count=("split", lambda s: int((s == "train").sum())),
        test_count=("split", lambda s: int((s == "test").sum())),
    )

    stats_df = raw_stats.merge(clean_stats, on="class_id", how="inner")
    stats_df["total_dropped"] = (
        stats_df["dup_md5_dropped"]
        + stats_df["corrupt_images"]
        + stats_df["invalid_bbox_images"]
        + stats_df["other_dropped"]
    )
    stats_df["test_ratio"] = (stats_df["test_count"] / stats_df["clean_images"]).round(4)

    stats_cols = [
        "class_id",
        "orig_class_id",
        "class_name",
        "raw_class_name",
        "orig_images",
        "dup_md5_dropped",
        "corrupt_images",
        "invalid_bbox_images",
        "other_dropped",
        "total_dropped",
        "clean_images",
        "grayscale_count",
        "redirected_rgb_count",
        "bbox_oob_raw_count",
        "bbox_clamped_count",
        "full_frame_bbox_count",
        "train_count",
        "test_count",
        "test_ratio",
    ]
    stats_df = stats_df[stats_cols].sort_values("class_id").reset_index(drop=True)

    assert (stats_df["orig_images"] - stats_df["total_dropped"] == stats_df["clean_images"]).all()
    assert (stats_df["train_count"] + stats_df["test_count"] == stats_df["clean_images"]).all()

    stats_df.to_csv(META_DIR / "dataset_stats.csv", index=False, encoding="utf-8-sig")

    min_c = int(stats_df["clean_images"].min())
    max_c = int(stats_df["clean_images"].max())
    mean_c = float(stats_df["clean_images"].mean())
    std_c = float(stats_df["clean_images"].std())
    lt55 = int((stats_df["clean_images"] < 55).sum())

    print(f"Tong anh goc (images.txt): {int(stats_df['orig_images'].sum())}")
    print(f"Loai do trung MD5: {int(stats_df['dup_md5_dropped'].sum())}")
    print(f"Anh hong (B2): {int(stats_df['corrupt_images'].sum())}")
    print(f"Bbox loi < 32px (B3): {int(stats_df['invalid_bbox_images'].sum())}")
    print(f"Loai khac: {int(stats_df['other_dropped'].sum())}")
    print(f"Tong anh sach (splits.csv): {len(splits_df)}")
    print(f"So anh Train: {len(train_df)} ({len(train_df)/len(splits_df)*100:.2f}%)")
    print(f"So anh Test: {len(test_df)} ({len(test_df)/len(splits_df)*100:.2f}%)")
    print(f"Phan bo clean_images/loai: min={min_c}, max={max_c}, mean={mean_c:.2f}, std={std_c:.2f}")
    print(f"Ty le mat can bang (max/min): {max_c / min_c:.2f} | So loai < 55 anh: {lt55}")
    print(f"Train min-max/loai: {int(stats_df['train_count'].min())}-{int(stats_df['train_count'].max())}")
    print(f"Test min-max/loai: {int(stats_df['test_count'].min())}-{int(stats_df['test_count'].max())}")
    print(f"Tong anh xam / redirected RGB: {int(stats_df['grayscale_count'].sum())} / {int(stats_df['redirected_rgb_count'].sum())}")
    print(f"Tong bbox vuot bien tho / da kep bien: {int(stats_df['bbox_oob_raw_count'].sum())} / {int(stats_df['bbox_clamped_count'].sum())}")

    dropped_classes = stats_df[stats_df["total_dropped"] > 0]
    if not dropped_classes.empty:
        print("Cac loai co anh bi loai:")
        print(
            dropped_classes[
                ["class_id", "class_name", "orig_images", "dup_md5_dropped", "clean_images", "train_count", "test_count"]
            ].to_string(index=False)
        )

    low_classes = stats_df.sort_values("clean_images").head(5)
    print("5 loai it anh nhat:")
    print(
        low_classes[["class_id", "class_name", "clean_images", "train_count", "test_count"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
