import argparse
import json
from collections import Counter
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


def percentile(sorted_values, fraction):
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, int(round(fraction * (len(sorted_values) - 1)))))
    return sorted_values[index]


def summarize_split(image_dir, class_names):
    class_counter = Counter()
    area_ratios = []
    aspect_ratios = []
    image_count = 0
    empty_label_files = 0

    for image_path in sorted(image_dir.rglob("*")):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image_count += 1
        label_path = find_label_path(image_path)
        if not label_path.exists():
            empty_label_files += 1
            continue

        lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            empty_label_files += 1
            continue

        for line in lines:
            class_id, x_center, y_center, width, height = line.split()
            del x_center, y_center
            class_name = class_names[int(class_id)]
            width = float(width)
            height = float(height)
            class_counter[class_name] += 1
            area_ratios.append(width * height)
            aspect_ratios.append(width / max(height, 1e-9))

    area_ratios.sort()
    aspect_ratios.sort()
    return {
        "images": image_count,
        "empty_images": empty_label_files,
        "objects_per_class": dict(class_counter.most_common()),
        "bbox_area_ratio": {
            "p10": percentile(area_ratios, 0.10),
            "p50": percentile(area_ratios, 0.50),
            "p90": percentile(area_ratios, 0.90),
        },
        "bbox_aspect_ratio": {
            "p10": percentile(aspect_ratios, 0.10),
            "p50": percentile(aspect_ratios, 0.50),
            "p90": percentile(aspect_ratios, 0.90),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze a YOLO dataset for class balance and box statistics.")
    parser.add_argument(
        "--data",
        required=True,
        help="Path to a YOLO data.yaml file.",
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional output JSON summary path.",
    )
    args = parser.parse_args()

    config = read_yaml(args.data)
    dataset_root = Path(config.get("path", Path(args.data).parent)).resolve()
    class_names = normalize_names(config["names"])

    summary = {
        "dataset_root": str(dataset_root),
        "classes": class_names,
        "splits": {},
    }

    for split_name, yaml_key in (("train", "train"), ("validation", "val"), ("test", "test")):
        if yaml_key not in config:
            continue
        image_dir = resolve_split_dir(dataset_root, config[yaml_key])
        if image_dir.exists():
            summary["splits"][split_name] = summarize_split(image_dir, class_names)

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
