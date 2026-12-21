# YOLO26-P2CA: High-Resolution Coordinate-Attentive End-to-End Object Detection

**YOLO26-P2CA** is a small-object-focused object detection architecture built on top of **Ultralytics YOLO26** for **ADAS perception** and **edge computer vision** (targeting **NVIDIA Jetson Orin NX 16 GB** deployment).

> **Technical Paper:** Read the full architecture write-up, 80-epoch apples-to-apples benchmark, and confusion matrix analysis in [`docs/YOLO26-P2CA_Paper.pdf`](docs/YOLO26-P2CA_Paper.pdf).

---

## What We Built on Top of YOLO26

Standard YOLO26 uses a 3-scale detection pyramid (`P3/8`, `P4/16`, `P5/32`), which loses spatial detail on small distant targets (`10–32 px` traffic lights, pedestrians, and cyclists). **YOLO26-P2CA** adds three targeted improvements while preserving YOLO26's NMS-free end-to-end head (`end2end=True`, `reg_max=1`):

1. **High-Resolution Stride-4 `P2/4` Detection Pathway (`160×160` at `640px`, `240×240` at `960px`)**  
   Extends the PANet neck with an extra 2× upsampling + `C3k2` branch fused with backbone layer `L2`, giving 4× finer spatial granularity while keeping the entire pretrained backbone intact for direct weight transfer.
2. **Linear-Complexity Coordinate Attention (`CoordAtt`)**  
   Custom `nn.Module` implemented in [`ultralytics/nn/modules/block.py`](ultralytics/nn/modules/block.py) and placed directly before the `P2/4` and `P3/8` small-object heads. Unlike quadratic self-attention ($O((H \cdot W)^2)$), `CoordAtt` factorizes pooling into 1D horizontal and vertical encodings at $O(H \cdot W)$ cost.
3. **Per-Class Weighted BCE Loss + Chrominance-Preserving Augmentation**  
   Applies gentle per-class weights via `trainer.model.class_weights` inside `v8DetectionLoss` to counter severe class imbalance (>20× between `car` and `traffic_light_amber`), and reduces HSV hue jitter (`hsv_h=0.005`) to prevent Red and Amber traffic lights from shifting into each other's color space.

---

## 80-Epoch Apples-to-Apples Results (`YOLO26n-P2CA @ 640×640`, RTX 2050 FP16)

Both models were evaluated on the **exact same cleaned 9-class COCO 2017 + BDD100K validation set** (`867` images, `11,432` instances, `batch=8`, `imgsz=640`):

| Model | Epochs | Params (Fused) | GFLOPs | Latency | Precision | Recall | `mAP@50` | `mAP@50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO26n (Baseline, P3–P5) | 80 | 2.39M | 5.4 | **4.5 ms** | 0.620 | **0.509** | 0.542 | **0.284** |
| **YOLO26n-P2CA (Ours, P2–P5 + CA)** | **80** | **2.40M** | **6.3** | **6.8 ms (~147 FPS)** | **0.638** | 0.496 | **0.551** | 0.283 |

**Small-object highlights (`mAP@50`):**
- **`traffic_light_amber`:** `0.365 → 0.401` (**`+0.036`**)
- **`pedestrian`:** `0.586 → 0.621` (**`+0.035`**)
- **`traffic_light_green`:** `0.549 → 0.576` (**`+0.027`**)
- **All 4 traffic-light classes average:** `0.422 → 0.445` (**`+0.023`**)
- **Trade-off:** `+2.3 ms` latency and minor dips on larger COCO classes (`cow`, `two_wheeler`, `bicycle`).

---

## Quick Start: Training `YOLO26s-P2CA @ 960×960` (Recommended for RTX 5070 Ti 16 GB)

The default configuration in [`train.py`](train.py) scales up to **`YOLO26s-P2CA` (`~9.5M` params) at `960×960`** for maximum small-object accuracy (targeting **35–50 FPS TensorRT FP16** on **Jetson Orin NX 16 GB**).

### 1. Clone the repository & create a virtual environment

```bash
git clone https://github.com/Taiyo0004/yolo26-p2ca.git
cd yolo26-p2ca
python -m venv .venv
# Linux / WSL:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
```

### 2. Install PyTorch (CUDA 12.8+ required for RTX 5070 Ti / Blackwell GPUs!)

> **Important for RTX 50-series (5070 Ti / 5080 / 5090):** Blackwell (`sm_120`) GPUs require **PyTorch with CUDA 12.8+ (`cu128`)**. Older `cu121`/`cu124` builds will fail with a CUDA kernel error.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

### 3. Download, clean, and verify COCO 2017 + BDD100K in ONE command

```bash
python scripts/prepare_datasets.py
```

This automatically runs all four steps in order:
1. `scripts/download_coco.py` — downloads a balanced COCO 2017 road subset (excluding conflicting generic `traffic light` images) into `datasets/coco_road/`.
2. `scripts/download_bdd100k.py` — downloads BDD100K images + color-coded traffic-light & `rider → pedestrian` labels fast from Hugging Face into `datasets/bdd100k_road/`.
3. `scripts/clean_dataset.py` — filters tiny `<10 px` distant background noise boxes and removes empty/corrupt pairs.
4. `scripts/check_dataset.py` — verifies zero missing files, zero corrupt images, zero bad labels, and zero train/val duplicates.

### 4. Start training `YOLO26s-P2CA @ 960×960`

```bash
python train.py
```

- Default settings in `train.py`: `MODEL_YAML = "models/yolo26s_p2_coordatt.yaml"`, `PRETRAINED_WEIGHTS = "yolo26s.pt"`, `IMGSZ = 960`, `BATCH = 8`, `EPOCHS = 80`, `hsv_h = 0.005`, custom `apply_class_weights` callback.
- On an **RTX 5070 Ti (16 GB)**, `batch=8` at `960×960` trains 80 epochs in **~75–95 minutes** (you can also try `BATCH = 12` if VRAM headroom permits).
- To run a **like-for-like `YOLO26s` baseline** (standard P3–P5 without P2CA) on the exact same dataset, change one line in `train.py`: `MODEL_YAML = "yolo26s.pt"`.
- On **4–8 GB VRAM GPUs**, lower `BATCH = 4` (or `2`) and `IMGSZ = 640`.

---

## Dataset Structure (No Need to Merge Datasets!)

> **Important:** You do **NOT** need to merge multiple datasets (such as COCO, BDD100K, and your own custom labeled images) into a single folder.
>
> Ultralytics natively supports passing a **list of folders** under `train:` and `val:` in one YAML file. For every image folder `.../images/train`, Ultralytics automatically finds the matching `.../labels/train` folder and trains across all listed datasets together.
>
> **Why keep datasets in separate folders?**
> - **Zero file duplication** — no copying gigabytes of images into one directory.
> - **No filename collisions** — two datasets can both have `00001.jpg` without overwriting each other.
> - **Easy debugging & updates** — add, remove, or re-label one dataset (e.g., your own track/camera footage) by adding or commenting out a single line in `datasets/combined.yaml`.

### Required Folder Layout

```text
yolo26-p2ca/
├── datasets/
│   ├── combined.yaml                 # Single YAML that references ALL datasets below
│   │
│   ├── coco_road/                    # Dataset 1 (auto-downloaded by prepare_datasets.py)
│   │   ├── images/
│   │   │   ├── train/
│   │   │   └── val/
│   │   └── labels/
│   │       ├── train/
│   │       └── val/
│   │
│   ├── bdd100k_road/                 # Dataset 2 (auto-downloaded by prepare_datasets.py)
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
│   ├── yolo26n_p2.yaml               # Nano P2/4 ablation config
│   ├── yolo26n_p2_coordatt.yaml      # Nano YOLO26n-P2CA config
│   └── yolo26s_p2_coordatt.yaml      # Small YOLO26s-P2CA config (default)
├── scripts/
│   ├── prepare_datasets.py           # One-command download + clean + verify
│   ├── download_coco.py
│   ├── download_bdd100k.py
│   ├── clean_dataset.py
│   └── check_dataset.py
├── docs/
│   ├── YOLO26-P2CA_Paper.pdf         # Architecture & 80-epoch benchmark paper
│   └── confusion_matrix_normalized.svg
├── ultralytics/                      # Modified Ultralytics package (includes CoordAtt)
└── train.py                          # Training entry point
```

### Real Working Example (`datasets/combined.yaml`)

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

---

## License & Attribution

This repository is built on top of [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLO26) and is distributed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [`LICENSE`](LICENSE) for details.
