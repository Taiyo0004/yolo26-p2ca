import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_BASE = "http://images.cocodataset.org"

# Map COCO category names to our unified 9-class IDs.
# Generic COCO "traffic light" is intentionally excluded to avoid
# label conflicts with BDD100K's color-specific traffic-light classes.
COCO_NAME_TO_CLASS = {
    "person": 0,
    "car": 1,
    "bus": 1,
    "truck": 1,
    "bicycle": 2,
    "motorcycle": 3,
    "cow": 4,
}

MAX_PER_CLASS_TRAIN = 1200
MAX_PER_CLASS_VAL = 200
DOWNLOAD_WORKERS = 16


def download_file(url, dest_path):
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True
    try:
        urllib.request.urlretrieve(url, dest_path)
        return True
    except Exception:
        return False


def download_image_task(task):
    url = task[0]
    dest_path = task[1]
    return download_file(url, dest_path)


def ensure_annotations(tmp_dir):
    zip_path = tmp_dir / "annotations_trainval2017.zip"
    train_json = tmp_dir / "annotations" / "instances_train2017.json"
    val_json = tmp_dir / "annotations" / "instances_val2017.json"

    if train_json.exists() and val_json.exists():
        return train_json, val_json

    tmp_dir.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        print("Downloading COCO 2017 annotations (~241 MB)...")
        urllib.request.urlretrieve(COCO_ANN_URL, zip_path)

    print("Extracting COCO 2017 annotations...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract("annotations/instances_train2017.json", tmp_dir)
        zf.extract("annotations/instances_val2017.json", tmp_dir)

    return train_json, val_json


def process_split(split_name, json_path, out_root, max_per_class):
    print()
    print("Processing COCO 2017 split:", split_name)
    with open(json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_id_to_cls = {}
    traffic_light_cat_id = -1
    for cat in coco["categories"]:
        name = cat["name"]
        cid = cat["id"]
        if name == "traffic light":
            traffic_light_cat_id = cid
        if name in COCO_NAME_TO_CLASS:
            cat_id_to_cls[cid] = COCO_NAME_TO_CLASS[name]

    images_by_id = {}
    for img in coco["images"]:
        images_by_id[img["id"]] = img

    anns_by_img = {}
    imgs_with_traffic_light = set()

    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue
        img_id = ann["image_id"]
        cat_id = ann["category_id"]
        if cat_id == traffic_light_cat_id:
            imgs_with_traffic_light.add(img_id)
            continue
        if cat_id not in cat_id_to_cls:
            continue
        if img_id not in anns_by_img:
            anns_by_img[img_id] = []
        anns_by_img[img_id].append(ann)

    class_to_img_ids = {}
    for cls_id in [0, 1, 2, 3, 4]:
        class_to_img_ids[cls_id] = []

    for img_id in anns_by_img:
        if img_id in imgs_with_traffic_light:
            continue
        present_classes = set()
        for ann in anns_by_img[img_id]:
            cls_id = cat_id_to_cls[ann["category_id"]]
            present_classes.add(cls_id)
        for cls_id in present_classes:
            class_to_img_ids[cls_id].append(img_id)

    rng = random.Random(42)
    selected_ids = set()
    for cls_id in [4, 3, 2, 0, 1]:
        candidates = class_to_img_ids[cls_id]
        rng.shuffle(candidates)
        count = 0
        for img_id in candidates:
            if count >= max_per_class:
                break
            selected_ids.add(img_id)
            count = count + 1

    img_dir = out_root / "images" / split_name
    lbl_dir = out_root / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    coco_folder = "train2017"
    if split_name == "val":
        coco_folder = "val2017"

    tasks = []
    for img_id in sorted(selected_ids):
        info = images_by_id[img_id]
        file_name = info["file_name"]
        img_w = float(info["width"])
        img_h = float(info["height"])

        yolo_lines = []
        for ann in anns_by_img[img_id]:
            cls_id = cat_id_to_cls[ann["category_id"]]
            bx, by, bw, bh = ann["bbox"]
            if bw <= 0.0 or bh <= 0.0:
                continue
            xc = (bx + bw / 2.0) / img_w
            yc = (by + bh / 2.0) / img_h
            wn = bw / img_w
            hn = bh / img_h
            if xc < 0.0:
                xc = 0.0
            if xc > 1.0:
                xc = 1.0
            if yc < 0.0:
                yc = 0.0
            if yc > 1.0:
                yc = 1.0
            if wn > 1.0:
                wn = 1.0
            if hn > 1.0:
                hn = 1.0
            yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

        if len(yolo_lines) == 0:
            continue

        stem = Path(file_name).stem
        lbl_path = lbl_dir / f"{stem}.txt"
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines) + "\n")

        url = f"{COCO_IMG_BASE}/{coco_folder}/{file_name}"
        dest_img = img_dir / file_name
        tasks.append((url, dest_img))

    print(f"Downloading {len(tasks)} COCO {split_name} images...")
    ok_count = 0
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        for ok in pool.map(download_image_task, tasks):
            if ok:
                ok_count = ok_count + 1

    print(f"COCO {split_name} complete: {ok_count}/{len(tasks)} images downloaded.")


def main():
    out_root = Path("datasets/coco_road")
    tmp_dir = Path("datasets/_tmp_coco")

    train_json, val_json = ensure_annotations(tmp_dir)
    process_split("train", train_json, out_root, MAX_PER_CLASS_TRAIN)
    process_split("val", val_json, out_root, MAX_PER_CLASS_VAL)
    print("COCO 2017 subset ready in:", out_root)


if __name__ == "__main__":
    main()
