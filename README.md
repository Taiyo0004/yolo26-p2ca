# YOLO26-P2CA: High-Resolution Coordinate-Attentive End-to-End Object Detection

**YOLO26-P2CA** is a lightweight, real-time object detection architecture built on top of **Ultralytics YOLO26n** for **ADAS perception** and **small-object edge computer vision**.

> **Technical Paper:** Read the full architecture write-up and experiments in [`docs/YOLO26-P2CA_Paper.pdf`](docs/YOLO26-P2CA_Paper.pdf).

---

## What We Built on Top of YOLO26n

Standard YOLO26n uses a 3-scale detection pyramid (`P3/8`, `P4/16`, `P5/32`), which loses spatial detail on small distant targets (5–15 px traffic lights, pedestrians, cyclists, and small aerial/industrial objects). **YOLO26-P2CA** adds three targeted improvements while preserving YOLO26's NMS-free end-to-end head (`end2end=True`, `reg_max=1`):

1. **High-Resolution Stride-4 `P2/4` Detection Pathway (`160×160`)**  
   Extends the PANet neck with an extra 2× upsampling + `C3k2` branch fused with backbone layer `L2`, giving 4× finer spatial granularity while keeping the entire pretrained YOLO26n backbone intact for direct weight transfer.
2. **Linear-Complexity Coordinate Attention (`CoordAtt`)**  
   Custom `nn.Module` implemented in [`ultralytics/nn/modules/block.py`](ultralytics/nn/modules/block.py) and placed directly before the `P2/4` and `P3/8` small-object heads. Unlike quadratic self-attention ($O((H \cdot W)^2)$), `CoordAtt` factorizes pooling into 1D horizontal and vertical encodings at $O(H \cdot W)$ cost, adding only **+2,544 parameters** (+0.1%).
3. **Per-Class Weighted BCE Loss + Chrominance-Preserving Augmentation**  
   Applies gentle per-class weights via `trainer.model.class_weights` inside `v8DetectionLoss` to counter severe class imbalance (>20× between `car` and `traffic_light_amber`), and reduces HSV hue jitter (`hsv_h=0.005`) to prevent Red and Amber traffic lights from shifting into each other's color space.

---

## Performance Summary (COCO 2017 + BDD100K, 640×640, RTX 2050 FP16)

| Model | Epochs | Params (Fused) | GFLOPs | Latency | `val/box_loss` | `mAP@50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO26n (Baseline, P3–P5) | 30 | 2.39M | 5.4 | 3.1 ms | 1.841 | 0.486 |
| YOLO26n (Baseline, P3–P5) | 80 | 2.39M | 5.4 | 3.1 ms | 1.823 | 0.508 |
| **YOLO26-P2CA (Ours)** | **30** | **2.40M** | **6.3** | **7.0 ms (~140 FPS)** | **1.736** | **0.493** |
| **YOLO26-P2CA (Ours, 9-cls)** | **80** | **~2.40M** | **~6.3** | *Training* | *Training* | *Training* |

---

## Quick Start

### 1. Clone and install in editable mode

```bash
git clone https://github.com/Taiyo0004/yolo26-p2ca.git
cd yolo26-p2ca
pip install -e .
```

> Make sure you install PyTorch with CUDA support matching your GPU before running training.

### 2. Prepare your datasets (see Dataset Structure below)

Place your datasets inside `datasets/` and update `datasets/combined.yaml` to point to your dataset folders.

### 3. Train YOLO26-P2CA

```bash
python train.py
```

By default, `train.py` builds the architecture from `models/yolo26n_p2_coordatt.yaml`, transfers pretrained backbone weights from `yolo26n.pt`, registers the custom `apply_class_weights` callback, and trains for 80 epochs at `640×640`.

---

## Dataset Structure (No Need to Merge Datasets!)

> **Important:** You do **NOT** need to merge multiple datasets (such as COCO, BDD100K, and your own custom labeled images) into a single folder.
>
> Ultralytics natively supports passing a **list of folders** under `train:` and `val:` in one YAML file. For every image folder `.../images/train`, Ultralytics automatically finds the matching `.../labels/train` folder and trains across all listed datasets together.
>
> **Why keep datasets in separate folders?**
> - **Zero file duplication** — no copying gigabytes of images into one directory.
> - **No filename collisions** — two datasets can both have `00001.jpg` without overwriting each other.
> - **Easy debugging & updates** — you can add, remove, or re-label one dataset (e.g., your custom camera footage) by adding or commenting out a single line in `combined.yaml`.

### Required Folder Layout

Every dataset folder simply needs `images/train`, `images/val`, `labels/train`, and `labels/val`:

```text
yolo26-p2ca/
├── datasets/
│   ├── combined.yaml                 # Single YAML that references ALL datasets below
│   │
│   ├── coco_road/                    # Dataset 1 (kept in its own folder)
│   │   ├── images/
│   │   │   ├── train/
│   │   │   │   ├── 000000000139.jpg
│   │   │   │   └── ...
│   │   │   └── val/
│   │   │       └── ...
│   │   └── labels/
│   │       ├── train/
│   │       │   ├── 000000000139.txt  # Exact same filename as image, .txt extension
│   │       │   └── ...
│   │       └── val/
│   │           └── ...
│   │
│   ├── bdd100k_road/                 # Dataset 2 (kept in its own folder)
│   │   ├── images/
│   │   │   ├── train/
│   │   │   └── val/
│   │   └── labels/
│   │       ├── train/
│   │       └── val/
│   │
│   └── custom_dataset/               # Optional Dataset 3 (your own labeled data)
│       ├── images/
│       │   ├── train/
│       │   └── val/
│       └── labels/
│           ├── train/
│           └── val/
├── models/
│   ├── yolo26n_p2.yaml               # P2/4 ablation config
│   └── yolo26n_p2_coordatt.yaml      # Full YOLO26-P2CA config
├── docs/
│   └── YOLO26-P2CA_Paper.pdf         # Architecture & benchmark paper
├── ultralytics/                      # Modified Ultralytics package (includes CoordAtt)
└── train.py                          # Training entry point
```

### Real Working Example (`datasets/combined.yaml`)

This is the exact multi-dataset configuration we use to train jointly on our curated **COCO 2017** and **BDD100K** road subsets without merging them into one folder:

```yaml
path: ./datasets
train:
  - coco_road/images/train
  - bdd100k_road/images/train
  # - custom_dataset/images/train   # Uncomment to include your own dataset
val:
  - coco_road/images/val
  - bdd100k_road/images/val
  # - custom_dataset/images/val

nc: 9
names:
  0: pedestrian
  1: car
  2: bicycle
  3: two_wheeler
  4: cow
  5: traffic_light
  6: traffic_light_red
  7: traffic_light_amber
  8: traffic_light_green
```

### YOLO Label `.txt` Format

Each `.txt` file under `labels/train/` or `labels/val/` contains one bounding box per line in normalized `[0, 1]` coordinates:

```text
<class_id> <x_center> <y_center> <width> <height>
```

Example (`000000000139.txt`):

```text
0 0.421875 0.512500 0.084375 0.245000
1 0.715625 0.602083 0.221875 0.191667
6 0.503125 0.214583 0.015625 0.037500
```

> **Tip:** Make sure every dataset uses the **exact same class ID mapping** (`0` = `pedestrian`, `1` = `car`, etc.) as defined in `datasets/combined.yaml`, and avoid label conflicts across datasets (for example, do not mix generic `traffic_light` labels from one dataset with color-specific `red`/`amber`/`green` labels from another without reconciling them).

---

## Repository Contents

- [`models/yolo26n_p2_coordatt.yaml`](models/yolo26n_p2_coordatt.yaml) — Full **YOLO26-P2CA** model architecture (`P2–P5` + `CoordAtt` at layers 20 and 24).
- [`models/yolo26n_p2.yaml`](models/yolo26n_p2.yaml) — Ablation model (`P2–P5` without `CoordAtt`).
- [`ultralytics/nn/modules/block.py`](ultralytics/nn/modules/block.py) — Custom `CoordAtt` PyTorch `nn.Module` implementation (registered in `__init__.py` and `tasks.py`).
- [`train.py`](train.py) — Clean training script with per-class weighted BCE loss callback and chrominance-preserving augmentation.
- [`datasets/combined.yaml`](datasets/combined.yaml) — Multi-dataset YAML template.
- [`docs/YOLO26-P2CA_Paper.pdf`](docs/YOLO26-P2CA_Paper.pdf) — Full research paper documenting architecture, equations, and benchmark results.

---

## License & Attribution

This repository is built on top of [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLO26) and is distributed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [`LICENSE`](LICENSE) for details.
