import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image


HF_API_BASE = "https://huggingface.co/api/datasets/ChaymaeRami/BDD100kSubset/tree/main"
HF_RAW_BASE = "https://huggingface.co/datasets/ChaymaeRami/BDD100kSubset/resolve/main"

MAX_TRAIN_IMAGES = 3500
MAX_VAL_IMAGES = 500
DOWNLOAD_WORKERS = 16


def list_hf_files(subpath, max_count):
    files = []
    url = f"{HF_API_BASE}/{subpath}"
    while url and len(files) < max_count:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            items = json.loads(resp.read().decode("utf-8"))
            for item in items:
                if item.get("type") == "file":
                    files.append(item["path"])
                    if len(files) >= max_count:
                        break
            link_header = resp.headers.get("Link", "")
            next_url = ""
            if 'rel="next"' in link_header:
                parts = link_header.split(",")
                for part in parts:
                    if 'rel="next"' in part:
                        start = part.find("<")
                        end = part.find(">")
                        if start != -1 and end != -1:
                            next_url = part[start + 1 : end]
            url = next_url
    return files


def map_bdd_object(obj):
    cat = obj.get("category", "").lower()
    if cat == "person" or cat == "pedestrian" or cat == "rider":
        return 0
    if cat == "car" or cat == "bus" or cat == "truck":
        return 1
    if cat == "bike" or cat == "bicycle":
        return 2
    if cat == "motor" or cat == "motorcycle":
        return 3
    if cat == "traffic light":
        attrs = obj.get("attributes", {})
        color = str(attrs.get("trafficLightColor", "none")).lower()
        if color == "red":
            return 6
        if color == "yellow" or color == "amber":
            return 7
        if color == "green":
            return 8
        return 5
    return -1


def download_pair_task(task):
    split_name = task[0]
    img_rel_path = task[1]
    img_dir = task[2]
    lbl_dir = task[3]

    file_name = Path(img_rel_path).name
    stem = Path(file_name).stem
    dest_img = img_dir / file_name
    dest_lbl = lbl_dir / f"{stem}.txt"

    if dest_img.exists() and dest_lbl.exists():
        return True

    img_url = f"{HF_RAW_BASE}/{img_rel_path}"
    lbl_url = f"{HF_RAW_BASE}/data/labels/100k/{split_name}/{stem}.json"

    try:
        with urllib.request.urlopen(lbl_url, timeout=20) as resp:
            label_data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False

    frames = label_data.get("frames", [])
    if len(frames) == 0:
        return False

    objects = frames[0].get("objects", [])
    raw_boxes = []
    for obj in objects:
        cls_id = map_bdd_object(obj)
        if cls_id == -1:
            continue
        box2d = obj.get("box2d")
        if box2d is None:
            continue
        raw_boxes.append((cls_id, box2d))

    if len(raw_boxes) == 0:
        return False

    try:
        urllib.request.urlretrieve(img_url, dest_img)
        with Image.open(dest_img) as im:
            img_w, img_h = im.size
    except Exception:
        if dest_img.exists():
            dest_img.unlink()
        return False

    yolo_lines = []
    for item in raw_boxes:
        cls_id = item[0]
        box2d = item[1]
        x1 = float(box2d["x1"])
        y1 = float(box2d["y1"])
        x2 = float(box2d["x2"])
        y2 = float(box2d["y2"])
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0.0 or bh <= 0.0:
            continue

        xc = ((x1 + x2) / 2.0) / float(img_w)
        yc = ((y1 + y2) / 2.0) / float(img_h)
        wn = bw / float(img_w)
        hn = bh / float(img_h)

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
        if dest_img.exists():
            dest_img.unlink()
        return False

    with open(dest_lbl, "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines) + "\n")

    return True


def process_split(split_name, out_root, max_images):
    print()
    print("Listing BDD100K subset files for split:", split_name)
    img_paths = list_hf_files(f"data/images_100k/100k/{split_name}", max_images)
    print(f"Found {len(img_paths)} BDD100K {split_name} images. Downloading images + labels...")

    img_dir = out_root / "images" / split_name
    lbl_dir = out_root / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for rel_path in img_paths:
        tasks.append((split_name, rel_path, img_dir, lbl_dir))

    ok_count = 0
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        for ok in pool.map(download_pair_task, tasks):
            if ok:
                ok_count = ok_count + 1

    print(f"BDD100K {split_name} complete: {ok_count}/{len(tasks)} image+label pairs saved.")


def main():
    out_root = Path("datasets/bdd100k_road")
    process_split("train", out_root, MAX_TRAIN_IMAGES)
    process_split("val", out_root, MAX_VAL_IMAGES)
    print("BDD100K subset ready in:", out_root)


if __name__ == "__main__":
    main()
