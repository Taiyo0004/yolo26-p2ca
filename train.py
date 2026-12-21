from pathlib import Path

import torch
from ultralytics import YOLO


# ============================================================
# Training Configuration (Default: YOLO26s-P2CA @ 960x960)
# Sized for 16 GB VRAM GPUs (e.g., RTX 5070 Ti / RTX 4080).
# For 4-8 GB GPUs, lower BATCH to 4 (or 2) and IMGSZ to 640.
# To run the standard YOLO26s baseline without P2CA, set:
#   MODEL_YAML = "yolo26s.pt"
# ============================================================
MODEL_YAML = "models/yolo26s_p2_coordatt.yaml"
PRETRAINED_WEIGHTS = "yolo26s.pt"
DATA_YAML = "datasets/combined.yaml"
IMGSZ = 960
BATCH = 8
EPOCHS = 80
PATIENCE = 20
WORKERS = 4
RUN_NAME = "yolo26s_p2_coordatt_960"


def apply_class_weights(trainer):
    weights = [
        1.2,  # 0: pedestrian
        0.9,  # 1: car
        1.2,  # 2: bicycle
        1.1,  # 3: two_wheeler
        1.0,  # 4: cow
        0.8,  # 5: traffic_light
        1.5,  # 6: traffic_light_red
        1.6,  # 7: traffic_light_amber
        1.3,  # 8: traffic_light_green
    ]
    trainer.model.class_weights = torch.tensor(weights, dtype=torch.float32)
    print("Applied custom class_weights to YOLO26 loss.")


def main():
    data_path = Path(DATA_YAML)
    if not data_path.exists():
        print("Dataset config not found:", data_path)
        print("Run `python scripts/prepare_datasets.py` first to download and prepare the datasets.")
        return

    if torch.cuda.is_available():
        device = 0
        gpu_name = torch.cuda.get_device_name(0)
        print("Using GPU:", gpu_name)
    else:
        device = "cpu"
        print("CUDA not available, using CPU")

    model = YOLO(MODEL_YAML)
    if MODEL_YAML.endswith(".yaml"):
        model.load(PRETRAINED_WEIGHTS)

    model.add_callback("on_pretrain_routine_end", apply_class_weights)

    results = model.train(
        data=str(data_path),
        epochs=EPOCHS,
        patience=PATIENCE,
        batch=BATCH,
        imgsz=IMGSZ,
        device=device,
        workers=WORKERS,
        optimizer="auto",
        amp=True,
        hsv_h=0.005,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,
        project="runs/yolo26_p2ca",
        name=RUN_NAME,
        save=True,
        plots=True,
    )

    print("Training finished.")
    print("Results saved in:", results.save_dir)


if __name__ == "__main__":
    main()
