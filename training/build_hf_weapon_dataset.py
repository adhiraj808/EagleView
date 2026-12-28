import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_label(value):
    value = value.strip().lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", value)


def load_label_map(path):
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    alias_to_class = {}
    ordered_classes = []

    for canonical_name, config in data.get("classes", {}).items():
        ordered_classes.append(canonical_name)
        alias_to_class[normalize_label(canonical_name)] = canonical_name
        for alias in config.get("aliases", []):
            alias_to_class[normalize_label(alias)] = canonical_name

    ignored = {normalize_label(item) for item in data.get("ignore", [])}
    return ordered_classes, alias_to_class, ignored


def resolve_category_names(dataset_split):
    category_feature = dataset_split.features["objects"]["category"].feature
    if hasattr(category_feature, "names"):
        return list(category_feature.names)
    raise ValueError("Could not resolve category names from the Hugging Face dataset features.")


def ensure_dirs(base_dir, split_names):
    directories = {}
    for split_name in split_names:
        image_dir = base_dir / "images" / split_name
        label_dir = base_dir / "labels" / split_name
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        directories[split_name] = (image_dir, label_dir)
    return directories


def convert_bbox_to_yolo(bbox, image_width, image_height):
    x_min, y_min, box_width, box_height = bbox
    x_center = (x_min + (box_width / 2.0)) / image_width
    y_center = (y_min + (box_height / 2.0)) / image_height
    width = box_width / image_width
    height = box_height / image_height
    return x_center, y_center, width, height


def save_data_yaml(output_dir, class_names):
    import yaml

    config = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/validation",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(class_names)},
    }
    (output_dir / "data.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face object-detection dataset and convert it to YOLO format."
    )
    parser.add_argument(
        "--dataset",
        default="Subh775/WeaponDetection",
        help="Hugging Face dataset id.",
    )
    parser.add_argument(
        "--output-dir",
        default="training/datasets/subh775_weapon_detection",
        help="Output directory for the converted YOLO dataset.",
    )
    parser.add_argument(
        "--label-map",
        default="training/label_map.yaml",
        help="Path to the canonical class mapping YAML file.",
    )
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        help="Keep images that have no mapped objects after filtering.",
    )
    args = parser.parse_args()

    from datasets import load_dataset

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    class_names, alias_to_class, ignored = load_label_map(args.label_map)
    class_to_index = {name: index for index, name in enumerate(class_names)}

    dataset = load_dataset(args.dataset)
    split_names = [split_name for split_name in ("train", "validation", "test") if split_name in dataset]
    if not split_names:
        raise ValueError("Expected at least one of train/validation/test splits in the dataset.")

    split_dirs = ensure_dirs(output_dir, split_names)
    raw_category_names = resolve_category_names(dataset[split_names[0]])

    summary = {
        "dataset": args.dataset,
        "output_dir": str(output_dir.resolve()),
        "classes": class_names,
        "splits": {},
        "ignored_labels": sorted(ignored),
        "unmapped_labels": {},
        "mapped_counts": {},
    }
    unmapped_counter = Counter()
    mapped_counter = Counter()

    for split_name in split_names:
        image_dir, label_dir = split_dirs[split_name]
        split_dataset = dataset[split_name]
        written_images = 0
        written_labels = 0
        empty_images = 0

        for sample_index, sample in enumerate(split_dataset):
            image = sample["image"].convert("RGB")
            image_width = int(sample.get("width") or image.width)
            image_height = int(sample.get("height") or image.height)
            image_stem = f"{split_name}_{sample.get('image_id', sample_index)}"
            image_path = image_dir / f"{image_stem}.jpg"
            label_path = label_dir / f"{image_stem}.txt"

            yolo_lines = []
            for bbox, category_id in zip(sample["objects"]["bbox"], sample["objects"]["category"]):
                raw_label = raw_category_names[int(category_id)]
                normalized = normalize_label(raw_label)
                if normalized in ignored:
                    continue

                canonical_label = alias_to_class.get(normalized)
                if canonical_label is None:
                    unmapped_counter[raw_label] += 1
                    continue

                x_center, y_center, width, height = convert_bbox_to_yolo(
                    bbox,
                    image_width,
                    image_height,
                )
                if width <= 0 or height <= 0:
                    continue

                class_index = class_to_index[canonical_label]
                yolo_lines.append(
                    f"{class_index} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
                )
                mapped_counter[canonical_label] += 1

            if yolo_lines or args.keep_empty:
                image.save(image_path, format="JPEG", quality=95)
                label_path.write_text("\n".join(yolo_lines), encoding="utf-8")
                written_images += 1
                written_labels += len(yolo_lines)
                if not yolo_lines:
                    empty_images += 1

        summary["splits"][split_name] = {
            "images": written_images,
            "labels": written_labels,
            "empty_images": empty_images,
        }

    summary["unmapped_labels"] = dict(unmapped_counter.most_common())
    summary["mapped_counts"] = dict(mapped_counter.most_common())
    (output_dir / "conversion_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    save_data_yaml(output_dir, class_names)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
