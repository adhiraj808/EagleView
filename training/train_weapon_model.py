import argparse


def main():
    parser = argparse.ArgumentParser(description="Train a larger YOLO weapon detector for EagleView.")
    parser.add_argument("--data", required=True, help="Path to the YOLO data.yaml file.")
    parser.add_argument("--model", default="yolov8s.pt", help="Base Ultralytics model checkpoint.")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", default="cpu", help="Device string, e.g. cpu, 0, or 0,1.")
    parser.add_argument("--project", default="runs/eagleview_train", help="Training project directory.")
    parser.add_argument("--name", default="weapon_large", help="Run name.")
    parser.add_argument("--workers", type=int, default=4, help="Data loader workers.")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    parser.add_argument("--cache", default="disk", help="Dataset cache mode: False, ram, or disk.")
    parser.add_argument("--resume", action="store_true", help="Resume the most recent checkpoint.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    train_args = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "workers": args.workers,
        "patience": args.patience,
        "cache": args.cache,
        "seed": args.seed,
        "close_mosaic": 10,
        "optimizer": "auto",
        "cos_lr": True,
        "plots": True,
        "degrees": 2.0,
        "translate": 0.05,
        "scale": 0.20,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.5,
        "flipud": 0.0,
        "mosaic": 0.3,
        "mixup": 0.0,
        "copy_paste": 0.0,
    }
    if args.resume:
        train_args["resume"] = True

    results = model.train(**train_args)
    print(results)


if __name__ == "__main__":
    main()
