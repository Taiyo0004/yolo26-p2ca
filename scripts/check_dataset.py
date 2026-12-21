import hashlib
from pathlib import Path

import yaml
from PIL import Image


def load_yaml_config(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data


def get_image_files(folder_path):
    extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    result = []
    if not folder_path.exists():
        return result
    for file_path in folder_path.iterdir():
        if file_path.is_file():
            suffix = file_path.suffix.lower()
            if suffix in extensions:
                result.append(file_path)
    result.sort()
    return result


def get_label_files(folder_path):
    result = []
    if not folder_path.exists():
        return result
    for file_path in folder_path.iterdir():
        if file_path.is_file():
            if file_path.suffix.lower() == ".txt":
                result.append(file_path)
    result.sort()
    return result


def get_file_hash(file_path):
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        chunk = f.read(65536)
        while chunk:
            hasher.update(chunk)
            chunk = f.read(65536)
    return hasher.hexdigest()


def check_split(split_name, base_path, split_entries, class_names):
    print()
    print("========================================")
    print("Checking split:", split_name)
    print("========================================")

    total_images = 0
    total_labels = 0
    missing_labels = 0
    missing_images = 0
    corrupt_images = 0
    empty_label_files = 0
    bad_label_lines = 0
    tiny_boxes = 0

    class_box_counts = {}
    class_image_counts = {}
    for class_id in class_names:
        class_box_counts[class_id] = 0
        class_image_counts[class_id] = 0

    image_hashes = set()

    if isinstance(split_entries, str):
        folder_list = [split_entries]
    else:
        folder_list = split_entries

    for rel_folder in folder_list:
        img_dir = base_path / rel_folder
        lbl_dir_str = str(rel_folder).replace("images", "labels", 1)
        lbl_dir = base_path / lbl_dir_str

        images = get_image_files(img_dir)
        labels = get_label_files(lbl_dir)

        total_images = total_images + len(images)
        total_labels = total_labels + len(labels)

        image_map = {}
        for img_path in images:
            image_map[img_path.stem] = img_path

        label_map = {}
        for lbl_path in labels:
            label_map[lbl_path.stem] = lbl_path

        for stem in label_map:
            if stem not in image_map:
                missing_images = missing_images + 1

        for stem in image_map:
            img_path = image_map[stem]

            if img_path.stat().st_size == 0:
                corrupt_images = corrupt_images + 1
                continue

            try:
                with Image.open(img_path) as im:
                    img_w, img_h = im.size
            except Exception:
                corrupt_images = corrupt_images + 1
                continue

            file_hash = get_file_hash(img_path)
            image_hashes.add(file_hash)

            if stem not in label_map:
                missing_labels = missing_labels + 1
                continue

            lbl_path = label_map[stem]
            with open(lbl_path, "r", encoding="utf-8") as f:
                raw_lines = f.readlines()

            valid_lines = []
            for line in raw_lines:
                cleaned = line.strip()
                if cleaned != "":
                    valid_lines.append(cleaned)

            if len(valid_lines) == 0:
                empty_label_files = empty_label_files + 1
                continue

            classes_in_this_image = set()

            for line in valid_lines:
                parts = line.split()
                if len(parts) != 5:
                    bad_label_lines = bad_label_lines + 1
                    continue

                try:
                    cls_id = int(parts[0])
                    xc = float(parts[1])
                    yc = float(parts[2])
                    bw = float(parts[3])
                    bh = float(parts[4])
                except ValueError:
                    bad_label_lines = bad_label_lines + 1
                    continue

                if cls_id not in class_names:
                    bad_label_lines = bad_label_lines + 1
                    continue

                if xc < 0.0 or xc > 1.0 or yc < 0.0 or yc > 1.0:
                    bad_label_lines = bad_label_lines + 1
                    continue

                if bw <= 0.0 or bw > 1.0 or bh <= 0.0 or bh > 1.0:
                    bad_label_lines = bad_label_lines + 1
                    continue

                box_pixel_w = bw * img_w
                box_pixel_h = bh * img_h
                if box_pixel_w < 10.0 or box_pixel_h < 10.0:
                    tiny_boxes = tiny_boxes + 1

                class_box_counts[cls_id] = class_box_counts[cls_id] + 1
                classes_in_this_image.add(cls_id)

            for cls_id in classes_in_this_image:
                class_image_counts[cls_id] = class_image_counts[cls_id] + 1

    print("Total images:       ", total_images)
    print("Total label files:  ", total_labels)
    print("Missing labels:     ", missing_labels)
    print("Missing images:     ", missing_images)
    print("Corrupt images:     ", corrupt_images)
    print("Empty label files:  ", empty_label_files)
    print("Bad label lines:    ", bad_label_lines)
    print("Tiny boxes (<10px): ", tiny_boxes)
    print()
    print("Class breakdown:")

    for class_id in sorted(class_names.keys()):
        name = class_names[class_id]
        img_cnt = class_image_counts[class_id]
        box_cnt = class_box_counts[class_id]
        status = ""
        if box_cnt == 0:
            status = " (empty)"
        print(f"  {class_id:2d} {name:24s} -> {img_cnt:5d} images, {box_cnt:6d} boxes{status}")

    return image_hashes


def main():
    yaml_path = Path("datasets/combined.yaml")
    if not yaml_path.exists():
        print("Could not find:", yaml_path)
        return

    config = load_yaml_config(yaml_path)
    base_path = Path(config["path"])
    raw_names = config["names"]

    class_names = {}
    for key in raw_names:
        class_names[int(key)] = raw_names[key]

    train_hashes = check_split("train", base_path, config["train"], class_names)
    val_hashes = check_split("val", base_path, config["val"], class_names)

    overlap = train_hashes.intersection(val_hashes)
    print()
    print("Duplicate images in both train and val:", len(overlap))


if __name__ == "__main__":
    main()
