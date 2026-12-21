from pathlib import Path
from PIL import Image


MIN_BOX_PIXELS = 10.0


def filter_tiny_boxes(dataset_root, min_pixels):
    if not dataset_root.exists():
        print("Dataset folder not found, skipping:", dataset_root)
        return

    for split in ["train", "val"]:
        img_dir = dataset_root / "images" / split
        lbl_dir = dataset_root / "labels" / split
        if not lbl_dir.exists():
            continue

        removed_boxes = 0
        kept_boxes = 0
        removed_images = 0

        for lbl_path in sorted(lbl_dir.glob("*.txt")):
            img_path = img_dir / f"{lbl_path.stem}.jpg"
            if not img_path.exists():
                lbl_path.unlink()
                continue

            try:
                with Image.open(img_path) as im:
                    img_w, img_h = im.size
            except Exception:
                lbl_path.unlink()
                img_path.unlink()
                removed_images = removed_images + 1
                continue

            kept_lines = []
            with open(lbl_path, "r", encoding="utf-8") as f:
                raw_lines = f.readlines()

            for raw_line in raw_lines:
                cleaned = raw_line.strip()
                if cleaned == "":
                    continue
                parts = cleaned.split()
                if len(parts) != 5:
                    continue

                bw = float(parts[3])
                bh = float(parts[4])
                bw_px = bw * img_w
                bh_px = bh * img_h

                if bw_px < min_pixels or bh_px < min_pixels:
                    removed_boxes = removed_boxes + 1
                else:
                    kept_lines.append(cleaned)
                    kept_boxes = kept_boxes + 1

            if len(kept_lines) == 0:
                lbl_path.unlink()
                img_path.unlink()
                removed_images = removed_images + 1
            else:
                with open(lbl_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(kept_lines) + "\n")

        print(
            f"{dataset_root.name} {split}: removed {removed_boxes} tiny boxes (<{min_pixels}px), "
            f"kept {kept_boxes} boxes, removed {removed_images} empty/corrupt images"
        )


def remove_cache_files(dataset_root):
    lbl_root = dataset_root / "labels"
    if not lbl_root.exists():
        return
    for cache_file in lbl_root.glob("*.cache"):
        cache_file.unlink()


def main():
    datasets_dir = Path("datasets")
    coco_root = datasets_dir / "coco_road"
    bdd_root = datasets_dir / "bdd100k_road"

    filter_tiny_boxes(coco_root, MIN_BOX_PIXELS)
    filter_tiny_boxes(bdd_root, MIN_BOX_PIXELS)
    remove_cache_files(coco_root)
    remove_cache_files(bdd_root)

    print("Dataset cleaning complete.")


if __name__ == "__main__":
    main()
