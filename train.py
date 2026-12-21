from pathlib import Path

import torch
from ultralytics import YOLO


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
    data_yaml = Path("datasets/combined.yaml")
    if not data_yaml.exists():
        print("Dataset config not found:", data_yaml)
        print("See README.md for how to structure your datasets folder.")
        return

    if torch.cuda.is_available():
        device = 0
        gpu_name = torch.cuda.get_device_name(0)
        print("Using GPU:", gpu_name)
    else:
        device = "cpu"
        print("CUDA not available, using CPU")

    model = YOLO("models/yolo26n_p2_coordatt.yaml")
    model.load("yolo26n.pt")
    model.add_callback("on_pretrain_routine_end", apply_class_weights)

    results = model.train(
        data=str(data_yaml),
        epochs=80,
        patience=20,
        batch=8,
        imgsz=640,
        device=device,
        workers=4,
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
        name="yolo26n_p2_coordatt_cw",
        save=True,
        plots=True,
    )

    print("Training finished.")
    print("Results saved in:", results.save_dir)


if __name__ == "__main__":
    main()
