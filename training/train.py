"""Train the EagleView detector. Run the same command again to continue an interrupted run.

    python training/train.py --preset laptop    # 4 GB GPU such as an RTX 3050
    python training/train.py --preset colab     # 16 GB Colab T4
"""

import argparse
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PRESETS = {
    # Needs about 2.6 GB of GPU memory and 7 GB of system memory. A second worker adds 1.4 GB and no speed.
    "laptop": {"model": "yolo26s.pt", "imgsz": 640, "batch": 8, "epochs": 40, "workers": 1},
    "colab": {"model": "yolo26s.pt", "imgsz": 640, "batch": 32, "epochs": 80, "workers": 2},
}

# Geometry changes imitate other camera positions: tilted, off-axis, overhead, near and far.
VIEWPOINT_AUGMENTATION = {
    "degrees": 15.0,
    "shear": 4.0,
    "perspective": 0.0005,
    "scale": 0.5,
    "translate": 0.1,
    "fliplr": 0.5,
    "flipud": 0.05,
    "mosaic": 1.0,
    "close_mosaic": 10,
    "mixup": 0.05,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=PRESETS, default="laptop")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "training/datasets/eagleview/data.yaml")
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--name", help="Run folder name. Defaults to the preset name.")
    parser.add_argument("--model", help="Starting weights, to override the preset.")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int, help="Lower this if the GPU runs out of memory.")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--time", type=float, help="Stop after about this many hours.")
    parser.add_argument("--fraction", type=float, default=1.0, help="Share of the training images to use.")
    parser.add_argument("--no-install", action="store_true", help="Do not copy the result into backend/models.")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO, settings
    from ultralytics.models.yolo.detect import DetectionTrainer

    settings.update({"sync": False})  # no usage analytics
    if not torch.cuda.is_available():
        raise SystemExit("No NVIDIA GPU found. Use training/EagleView_Colab.ipynb on a free Colab T4 instead.")

    class Trainer(DetectionTrainer):
        """Validates without extra workers. The default starts twice as many, which can exhaust RAM."""

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            workers = self.args.workers
            if mode != "train":
                self.args.workers = 0
            try:
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            finally:
                self.args.workers = workers

    options = dict(PRESETS[args.preset])
    options.update({key: getattr(args, key) for key in options if getattr(args, key) is not None})
    run_dir = args.project.resolve() / (args.name or args.preset)
    last = run_dir / "weights" / "last.pt"

    if last.exists() and torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) >= 0:
        print(f"Continuing from {last}")
        # Only these may change halfway, for example to lower memory use after a crash.
        changes = {key: getattr(args, key) for key in ("batch", "workers") if getattr(args, key) is not None}
        YOLO(str(last)).train(resume=True, trainer=Trainer, **changes)
    elif last.exists():
        print(f"{run_dir} is already finished. Pass a new --name to train again.")
    else:
        model = YOLO(options.pop("model"))
        model.train(
            trainer=Trainer,
            data=str(args.data.resolve()),
            project=str(run_dir.parent),
            name=run_dir.name,
            exist_ok=True,
            device=0,
            amp=True,
            cos_lr=True,
            patience=15,
            seed=42,
            time=args.time,
            fraction=args.fraction,
            plots=True,
            **options,
            **VIEWPOINT_AUGMENTATION,
        )

    best = run_dir / "weights" / "best.pt"
    if not args.no_install and (PROJECT_ROOT / "backend").exists():
        target = PROJECT_ROOT / "backend" / "models" / "eagleview.pt"
        if target.exists():
            shutil.copy2(target, target.with_name("eagleview_previous.pt"))
        shutil.copy2(best, target)
        print(f"Installed {best} as {target}")
    else:
        print(f"Best weights: {best}")


if __name__ == "__main__":
    main()
