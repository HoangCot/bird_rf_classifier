# Kiểm tra khớp image_id với 3 file txt gốc
## tham chiếu dữ liệu đến lớp thuộc tính attributes để lấy info cho chim lưu ở data/metadata/bird_info.csv 

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("dataset/CUB_200_2011")
META_DIR = Path("data/metadata")
MODELS_DIR = Path("models")
STEP3_CSV = META_DIR / "step3_clean.csv"

ATTR_MAT_PATH = ROOT / "attributes" / "class_attribute_labels_continuous.txt"
ATTR_NAMES_CANDIDATES = [
    ROOT / "attributes" / "attributes.txt",
    ROOT / "attributes.txt",
]

PROB_THRESHOLD = 60.0
MIN_ATTRS = 3
MAX_ATTRS = 5


def find_attr_names_path() -> Path:
    for p in ATTR_NAMES_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Khong tim thay attributes.txt trong dataset/CUB_200_2011/attributes/ "
        "hoac dataset/CUB_200_2011/"
    )


def clean_class_name(raw_name: str) -> str:
    return re.sub(r"^\d+\.", "", str(raw_name)).replace("_", " ").strip()


def format_attr_name(raw_attr: str) -> str:
    text = str(raw_attr).strip()
    if "::" in text:
        group, value = text.split("::", 1)
        group = group.removeprefix("has_").replace("_", " ").strip()
        value = value.replace("_", " ").strip()
        return f"{group}: {value}"
    return text.removeprefix("has_").replace("_", " ").strip()


def main():
    META_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    images_df = pd.read_csv(ROOT / "images.txt", sep=r"\s+", names=["image_id", "rel_path"])
    labels_df = pd.read_csv(ROOT / "image_class_labels.txt", sep=r"\s+", names=["image_id", "class_id"])
    bboxes_df = pd.read_csv(ROOT / "bounding_boxes.txt", sep=r"\s+", names=["image_id", "x", "y", "w", "h"])
    classes_df = pd.read_csv(ROOT / "classes.txt", sep=r"\s+", names=["class_id", "class_name"])

    for name, table in [
        ("images.txt", images_df),
        ("image_class_labels.txt", labels_df),
        ("bounding_boxes.txt", bboxes_df),
    ]:
        if not table["image_id"].is_unique:
            dup_n = int(table["image_id"].duplicated().sum())
            raise ValueError(f"{name} co {dup_n} image_id bi trung")

    ids_img = set(images_df["image_id"])
    ids_lbl = set(labels_df["image_id"])
    ids_box = set(bboxes_df["image_id"])
    if not (ids_img == ids_lbl == ids_box):
        raise ValueError(
            f"Lech image_id giua 3 file: "
            f"img-lbl={len(ids_img - ids_lbl)}, lbl-img={len(ids_lbl - ids_img)}, "
            f"img-box={len(ids_img - ids_box)}, box-img={len(ids_box - ids_img)}"
        )

    assert classes_df["class_id"].is_unique, "classes.txt co class_id trung"
    expected_classes = set(range(1, 201))
    assert set(classes_df["class_id"]) == expected_classes, "classes.txt khong du 1..200"
    assert set(labels_df["class_id"]) == expected_classes, "image_class_labels.txt khong du 1..200"

    classes_df = classes_df.sort_values("class_id").reset_index(drop=True)
    classes_df["orig_class_id"] = classes_df["class_id"].astype(int)
    classes_df["class_id"] = classes_df["orig_class_id"] - 1
    classes_df["raw_class_name"] = classes_df["class_name"].astype(str)
    classes_df["display_name"] = classes_df["raw_class_name"].map(clean_class_name)

    label_map = {
        str(int(r.class_id)): r.display_name
        for r in classes_df.itertuples(index=False)
    }
    label_map_path = MODELS_DIR / "label_map.json"
    with label_map_path.open("w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

    step3_df = pd.read_csv(STEP3_CSV)
    assert step3_df["image_id"].is_unique, "step3_clean.csv co image_id bi trung"
    if "rel_path" in step3_df.columns:
        assert step3_df["rel_path"].is_unique, "step3_clean.csv co rel_path bi trung"

    step3_ids = set(step3_df["image_id"].astype(int))
    missing_in_raw = step3_ids - ids_lbl
    dropped_ids = sorted(ids_lbl - step3_ids)
    assert not missing_in_raw, f"step3_clean.csv co {len(missing_in_raw)} image_id ngoai file goc"

    check_df = step3_df[["image_id", "class_id"]].copy()
    check_df["image_id"] = check_df["image_id"].astype(int)
    check_df = check_df.merge(
        labels_df.rename(columns={"class_id": "lbl_class_id"}),
        on="image_id",
        how="inner",
    )
    assert len(check_df) == len(step3_df), "Khong ghep du image_id trong step3_clean.csv"
    assert (check_df["class_id"].astype(int) == check_df["lbl_class_id"].astype(int)).all(), (
        "Co image_id trong step3_clean.csv lech class_id so voi image_class_labels.txt"
    )

    clean_name_by_id = {int(k): v for k, v in label_map.items()}
    step4_df = step3_df.copy()
    step4_df["orig_class_id"] = step4_df["class_id"].astype(int)
    step4_df["raw_class_name"] = step4_df["class_name"].astype(str)
    step4_df["class_id"] = step4_df["orig_class_id"] - 1
    step4_df["class_name"] = step4_df["class_id"].map(clean_name_by_id)
    assert set(step4_df["class_id"]) == set(range(200)), "step4_clean.csv khong du 200 loai (0..199)"
    assert step4_df["class_name"].notna().all()

    step4_out = META_DIR / "step4_clean.csv"
    step4_df.to_csv(step4_out, index=False)

    attr_names_path = find_attr_names_path()
    attrs_df = pd.read_csv(attr_names_path, sep=r"\s+", names=["attr_id", "attr_name"])
    attrs_df = attrs_df.sort_values("attr_id").reset_index(drop=True)
    attr_labels = [format_attr_name(a) for a in attrs_df["attr_name"]]

    mat = np.loadtxt(ATTR_MAT_PATH, dtype=np.float32)
    assert mat.shape == (len(classes_df), len(attrs_df)), (
        f"Kich thuoc ma tran thuoc tinh khong khop: {mat.shape} != {(len(classes_df), len(attrs_df))}"
    )
    assert not np.isnan(mat).any(), "Ma tran thuoc tinh co NaN"

    threshold = PROB_THRESHOLD if float(mat.max()) > 1.0 else PROB_THRESHOLD / 100.0
    scale_mult = 1.0 if float(mat.max()) > 1.0 else 100.0

    counts_by_class = step4_df.groupby("class_id")["image_id"].count().to_dict()
    bird_rows = []
    fallback_count = 0

    for row in classes_df.itertuples(index=False):
        cid = int(row.class_id)
        scores = mat[cid]
        order = np.argsort(scores)[::-1]
        above_idx = [int(i) for i in order if scores[i] >= threshold]

        if len(above_idx) >= MIN_ATTRS:
            selected = above_idx[:MAX_ATTRS]
            used_fallback = False
        else:
            selected = [int(i) for i in order[:MIN_ATTRS]]
            used_fallback = True
            fallback_count += 1

        top_attrs_text = "; ".join(attr_labels[i] for i in selected)
        top_attrs_scores = "; ".join(
            f"{attr_labels[i]} ({scores[i] * scale_mult:.1f}%)" for i in selected
        )

        bird_rows.append({
            "class_id": cid,
            "orig_class_id": int(row.orig_class_id),
            "raw_class_name": row.raw_class_name,
            "display_name": row.display_name,
            "scientific_name": "",
            "num_images": int(counts_by_class.get(cid, 0)),
            "attrs_ge_60_count": len(above_idx),
            "used_fallback_attr": used_fallback,
            "top_attributes": top_attrs_text,
            "top_attributes_scores": top_attrs_scores,
        })

    bird_info_df = pd.DataFrame(bird_rows)
    bird_info_out = META_DIR / "bird_info.csv"
    bird_info_df.to_csv(bird_info_out, index=False, encoding="utf-8-sig")

    print("Kiem tra khop 1-1 image_id giua 3 file goc: OK")
    if dropped_ids:
        print(
            f"Anh da loai so voi 3 file goc ({len(labels_df)} -> {len(step3_df)}): "
            f"image_id={dropped_ids}"
        )
    print(f"So dong hop le: {len(step4_df)} | So loai: {len(bird_info_df)}")
    print(f"Khoang class_id moi: {int(step4_df['class_id'].min())} - {int(step4_df['class_id'].max())}")
    print(f"File attributes.txt dang dung: {attr_names_path}")
    print(f"Ma tran thuoc tinh: {mat.shape} | min={mat.min():.2f}, max={mat.max():.2f}")
    print(f"So loai dung fallback (< {MIN_ATTRS} thuoc tinh >= {PROB_THRESHOLD:.0f}%): {fallback_count}")
    print("Mau 3 loai dau trong bird_info.csv:")
    print(
        bird_info_df[["class_id", "display_name", "num_images", "attrs_ge_60_count", "top_attributes_scores"]]
        .head(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
