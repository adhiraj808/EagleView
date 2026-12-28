import argparse
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def normalize_names(names):
    if isinstance(names, dict):
        return [names[key] for key in sorted(names, key=lambda item: int(item))]
    return list(names)


def resolve_split_dir(dataset_root, split_value):
    split_path = Path(split_value)
    if not split_path.is_absolute():
        split_path = dataset_root / split_path
    return split_path


def find_label_path(image_path):
    return Path(str(image_path).replace("\\images\\", "\\labels\\")).with_suffix(".txt")


def write_yaml(path, data):
    import yaml

    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Merge multiple YOLO datasets into one normalized dataset.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Directories that contain YOLO data.yaml files.",
    )
    parser.add_argument(
        "--output-dir",
        default="training/datasets/eagleview_merged",
        help="Merged dataset output directory.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_images = {}
    output_labels = {}
    for split_name in ("train", "validation", "test"):
        output_images[split_name] = output_dir / "images" / split_name
        output_labels[split_name] = output_dir / "labels" / split_name
        output_images[split_name].mkdir(parents=True, exist_ok=True)
        output_labels[split_name].mkdir(parents=True, exist_ok=True)

    target_names = None

    for dataset_arg in args.datasets:
        dataset_dir = Path(dataset_arg)
        config = read_yaml(dataset_dir / "data.yaml")
        dataset_root = Path(config.get("path", dataset_dir)).resolve()
        source_names = normalize_names(config["names"])

        if target_names is None:
            target_names = source_names

        source_to_target = {}
        for source_index, source_name in enumerate(source_names):
            if source_name not in target_names:
                raise ValueError(
                    f"Class '{source_name}' from {dataset_dir} is not present in the target taxonomy."
                )
            source_to_target[source_index] = target_names.index(source_name)

        for split_name, yaml_key in (("train", "train"), ("validation", "val"), ("test", "test")):
            if yaml_key not in config:
                continue

            source_image_dir = resolve_split_dir(dataset_root, config[yaml_key])
            if not source_image_dir.exists():
                continue

            for image_path in sorted(source_image_dir.rglob("*")):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                label_path = find_label_path(image_path)
                if not label_path.exists():
                    continue

                target_stem = f"{dataset_dir.name}_{image_path.stem}"
                target_image_path = output_images[split_name] / f"{target_stem}{image_path.suffix.lower()}"
                target_label_path = output_labels[split_name] / f"{target_stem}.txt"

                shutil.copy2(image_path, target_image_path)

                rewritten_lines = []
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    parts = line.split()
                    source_class = int(parts[0])
                    target_class = source_to_target[source_class]
                    rewritten_lines.append(" ".join([str(target_class)] + parts[1:]))

                target_label_path.write_text("\n".join(rewritten_lines), encoding="utf-8")

    write_yaml(
        output_dir / "data.yaml",
        {
            "path": str(output_dir.resolve()),
            "train": "images/train",
            "val": "images/validation",
            "test": "images/test",
            "names": {index: name for index, name in enumerate(target_names or [])},
        },
    )

    print(f"Merged dataset written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
