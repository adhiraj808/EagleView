"""Add scenes with half-hidden weapons to the dataset made by build_dataset.py.

    python training/make_hidden.py

Real weapons are cut out of the training photos, turned to a random 3D angle, blended into
cluttered everyday scenes, and partly covered by other objects. Harmless items (phones,
wallets, umbrellas) are pasted in the same way, so "looks pasted" never means "weapon".

It also writes a separate "hidden" test set. Its weapons and scenes come from the test and
validation photos, so nothing in it was seen in training.
"""

import argparse
import gc
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["Gun", "Blade", "Scissors", "Phone", "Wallet", "Banknote", "Card", "Umbrella"]
WEAPONS = {0, 1, 2}
CUTOUT_MAX = 512  # scenes never show an object larger than this, and bigger cutouts fill the RAM


def read_image(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def read_rows(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        label, *box = line.split()
        rows.append((int(label), *map(float, box)))
    return rows


def label_path(image):
    return image.parent.parent.parent / "labels" / image.parent.name / f"{image.stem}.txt"


# --------------------------------------------------------------- cutouts


def limit_size(cutout):
    """Limit the size, and always return a copy so the full photo behind it can be freed."""
    scale = CUTOUT_MAX / max(cutout.shape[:2])
    return cv2.resize(cutout, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else cutout.copy()


def cut_objects(images, per_class, sam, rng):
    """Use SAM to trace labelled objects. Returns [(class, BGRA cutout)]."""
    images = list(images)
    rng.shuffle(images)
    counts, cutouts = Counter(), []
    for path in images:
        if all(counts[label] >= wanted for label, wanted in per_class.items()):
            break
        rows = [row for row in read_rows(label_path(path)) if counts[row[0]] < per_class.get(row[0], 0)]
        # Two touching objects are hard to trace apart, so use photos with one clear object.
        if len(rows) != 1:
            continue
        label, x, y, w, h = rows[0]
        image = read_image(path)
        height, width = image.shape[:2]
        if min(w * width, h * height) < 60 or max(w * width, h * height) < 140 or w * h > 0.85:
            continue
        box = [(x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height]
        result = sam.predict(image, bboxes=[box], verbose=False)[0]
        if result.masks is None or len(result.masks.data) == 0:
            continue
        mask = result.masks.data[0].cpu().numpy().astype(np.uint8)
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        x1, y1 = max(0, x1), max(0, y1)
        inside = mask[y1:y2, x1:x2]
        if inside.size == 0:
            continue
        filled = inside.mean()
        ys, xs = np.nonzero(inside)
        # Reject traces that spill out of the label, fill it like a slab, or cover only a part.
        spill = 1 - inside.sum() / max(1, mask.sum())
        limit = 0.8 if label in WEAPONS else 0.99
        if not 0.12 < filled < limit or spill > 0.08:
            continue
        if np.ptp(xs) < 0.8 * (x2 - x1) or np.ptp(ys) < 0.8 * (y2 - y1):
            continue
        cutouts.append((label, limit_size(np.dstack([image[y1:y2, x1:x2], inside * 255]))))
        counts[label] += 1
    return cutouts, counts


def coco_annotations(coco):
    """COCO outlines for our photos only. The full file takes gigabytes of RAM, so it is read just once."""
    chosen, small = coco / "selection.json", coco / "instances_selected.json"
    if not small.exists() or small.stat().st_mtime < chosen.stat().st_mtime:
        names = set(json.loads(chosen.read_text(encoding="utf-8")))
        data = json.loads((coco / "instances_train2017.json").read_text(encoding="utf-8"))
        images = [image for image in data["images"] if image["file_name"] in names]
        ids = {image["id"] for image in images}
        items = [item for item in data["annotations"] if item["image_id"] in ids]
        text = json.dumps({"images": images, "annotations": items, "categories": data["categories"]})
        small.write_text(text, encoding="utf-8")
        del data, images, items, text
        gc.collect()
    return json.loads(small.read_text(encoding="utf-8"))


def coco_occluders(data, image_dir, allowed, limit, rng):
    """Ordinary objects outlined by hand in COCO, used to cover part of a weapon."""
    names = {category["id"]: category["name"] for category in data["categories"]}
    files = {image["id"]: image["file_name"] for image in data["images"] if image["file_name"] in allowed}
    skip = {"knife", "scissors", "cell phone", "umbrella", "person"}
    items = [
        item
        for item in data["annotations"]
        if item["image_id"] in files
        and not item["iscrowd"]
        and names[item["category_id"]] not in skip
        and min(item["bbox"][2:]) > 60
        and item["area"] > 0.4 * item["bbox"][2] * item["bbox"][3]
    ]
    rng.shuffle(items)
    cutouts = []
    for item in items[:limit]:
        image = read_image(image_dir / files[item["image_id"]])
        mask = np.zeros(image.shape[:2], np.uint8)
        for polygon in item["segmentation"]:
            cv2.fillPoly(mask, [np.array(polygon, np.float32).reshape(-1, 2).round().astype(np.int32)], 255)
        x, y, w, h = (int(value) for value in item["bbox"])
        cutouts.append(limit_size(np.dstack([image, mask])[y : y + h, x : x + w]))
    return cutouts


# ------------------------------------------------------------- composing


def turn(cutout, length, rng, tilt=55):
    """View a flat cutout from a random 3D angle and scale its longest side to `length`."""
    height, width = cutout.shape[:2]
    yaw, pitch = np.radians(rng.uniform(-tilt, tilt)), np.radians(rng.uniform(-tilt, tilt))
    roll = np.radians(rng.uniform(0, 360))
    around_y = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    around_x = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    around_z = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    corners = np.array([[-width, -height, 0], [width, -height, 0], [width, height, 0], [-width, height, 0]]) / 2
    points = corners @ (around_z @ around_x @ around_y).T
    distance = 2.5 * max(height, width)
    flat = points[:, :2] * (distance / (distance + points[:, 2:]))
    flat -= flat.min(axis=0)
    flat *= length / flat.max()
    size = np.maximum(np.ceil(flat.max(axis=0)).astype(int), 8)
    source = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    # Shrink first when the change is large, otherwise fine detail turns into jagged noise.
    shrink = length / max(height, width)
    if shrink < 0.5:
        cutout = cv2.resize(cutout, None, fx=shrink * 2, fy=shrink * 2, interpolation=cv2.INTER_AREA)
        source *= np.array([cutout.shape[1] / width, cutout.shape[0] / height], np.float32)
    matrix = cv2.getPerspectiveTransform(source, flat.astype(np.float32))
    return cv2.warpPerspective(cutout, matrix, (int(size[0]), int(size[1])), flags=cv2.INTER_LINEAR)


def paste(scene, cutout, x, y, blend, rng):
    """Paste with soft edges, shifting the colours towards the spot it lands on. Returns a full-size mask."""
    height, width = scene.shape[:2]
    h, w = cutout.shape[:2]
    left, top, right, bottom = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
    mask = np.zeros((height, width), np.uint8)
    if right <= left or bottom <= top:
        return mask
    part = cutout[top - y : bottom - y, left - x : right - x]
    alpha = cv2.GaussianBlur(part[..., 3], (3, 3), 0).astype(np.float32)[..., None] / 255
    spot = scene[top:bottom, left:right].astype(np.float32)
    colour = part[..., :3].astype(np.float32)
    solid = part[..., 3] > 127
    if solid.sum() > 20:
        mean, spread = colour[solid].mean(axis=0), colour[solid].std() + 1
        target_mean, target_spread = spot.mean(axis=(0, 1)), min(spot.std() + 1, spread * 1.3)
        matched = (colour - mean) * (target_spread / spread) + target_mean
        colour = colour * (1 - blend) + matched * blend
    colour *= rng.uniform(0.75, 1.15)
    scene[top:bottom, left:right] = np.clip(spot * (1 - alpha) + colour * alpha, 0, 255).astype(np.uint8)
    mask[top:bottom, left:right] = solid
    return mask


def make_scene(background, rows, target, extras, covers, rng):
    """Return (image, label rows) with `target` partly hidden, or None if it ended up too hidden."""
    scene = background.copy()
    height, width = scene.shape[:2]
    taken = np.zeros((height, width), np.uint8)
    for _, x, y, w, h in rows:
        cv2.rectangle(
            taken,
            (int((x - w / 2) * width), int((y - h / 2) * height)),
            (int((x + w / 2) * width), int((y + h / 2) * height)),
            1,
            -1,
        )

    placed = []
    for label, cutout in [target, *extras]:
        for _ in range(12):
            view = turn(cutout, rng.uniform(0.12, 0.4) * max(height, width), rng)
            h, w = view.shape[:2]
            x, y = rng.randint(-w // 6, max(0, width - w + w // 6)), rng.randint(-h // 6, max(0, height - h + h // 6))
            area = taken[max(0, y) : y + h, max(0, x) : x + w]
            if area.size and area.mean() < 0.05:
                break
        else:
            continue
        mask = paste(scene, view, x, y, rng.uniform(0.05, 0.55), rng)
        if mask.sum() < 150:
            continue
        taken |= mask
        placed.append([label, mask, int((view[..., 3] > 127).sum())])
    if not placed or placed[0][0] != target[0]:
        return None

    labels = []
    for index, (label, mask, full) in enumerate(placed):
        hide = rng.uniform(0.1, 0.45) if index == 0 else rng.uniform(0, 0.4)
        for _ in range(6):
            if hide < 0.1:
                break
            ys, xs = np.nonzero(mask)
            pick = rng.randrange(len(xs))
            size = max(np.ptp(xs), np.ptp(ys)) * rng.uniform(0.4, 0.9)
            cover = turn(rng.choice(covers), max(12, size), rng, tilt=25)
            h, w = cover.shape[:2]
            x, y = int(xs[pick] - w / 2), int(ys[pick] - h / 2)
            solid = np.zeros((height, width), bool)
            left, top, right, bottom = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
            solid[top:bottom, left:right] = cover[top - y : bottom - y, left - x : right - x, 3] > 127
            remaining = (mask.astype(bool) & ~solid).sum() / full
            if remaining < 0.5 or 1 - remaining > hide + 0.1:
                continue
            on_top = paste(scene, cover, x, y, rng.uniform(0, 0.3), rng).astype(bool)
            for other in placed:
                other[1][on_top] = 0
            if 1 - remaining >= hide - 0.1:
                break
    for index, (label, mask, full) in enumerate(placed):
        if mask.sum() / full < 0.4:
            if index == 0:
                return None
            continue
        ys, xs = np.nonzero(mask)
        x1, x2, y1, y2 = xs.min() / width, (xs.max() + 1) / width, ys.min() / height, (ys.max() + 1) / height
        labels.append((label, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))

    if rng.random() < 0.3:
        scene = cv2.GaussianBlur(scene, (3, 3), rng.uniform(0.4, 1.2))
    if rng.random() < 0.3:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(3, 10), scene.shape)
        scene = np.clip(scene + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.15:
        scene = cv2.cvtColor(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.3:
        scene = np.clip(scene * rng.uniform(0.35, 0.75), 0, 255).astype(np.uint8)  # dim room
    return scene, [*rows, *labels]


def make_set(data, split, count, weapons, decoys, covers, backgrounds, rng):
    made, tries = 0, 0
    while made < count and tries < count * 6:
        tries += 1
        path = rng.choice(backgrounds)
        rows = read_rows(label_path(path))
        background = read_image(path)
        extras = rng.choices(decoys, k=rng.randint(0, 2)) if decoys else []
        result = make_scene(background, rows, rng.choice(weapons), extras, covers, rng)
        if result is None:
            continue
        image, labels = result
        name = f"hidden_{made:05d}"
        quality = [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 93)]
        cv2.imencode(".jpg", image, quality)[1].tofile(str(data / "images" / split / f"{name}.jpg"))
        (data / "labels" / split / f"{name}.txt").write_text(
            "\n".join(" ".join([str(label), *(f"{value:.6f}" for value in box)]) for label, *box in labels),
            encoding="utf-8",
        )
        made += 1
        if made % 500 == 0:
            print(f"  {made} of {count} scenes", flush=True)
    return made


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("training/datasets/eagleview"))
    parser.add_argument("--coco", type=Path, default=Path("training/datasets/raw/coco"))
    parser.add_argument("--train", type=int, default=3500, help="Hidden-weapon scenes to add to training.")
    parser.add_argument("--test", type=int, default=300, help="Hidden-weapon scenes in the test set.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from ultralytics import SAM, settings

    settings.update({"sync": False})
    outlines = coco_annotations(args.coco)
    sam = SAM(str(args.coco.parent / "mobile_sam.pt"))
    rng = random.Random(args.seed)
    for split in ("train", "hidden"):
        for kind in ("images", "labels"):
            folder = args.data / kind / split
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob("hidden_*"):
                old.unlink()

    selection = json.loads((args.coco / "selection.json").read_text(encoding="utf-8"))
    origin = json.loads((args.data / "sources.json").read_text(encoding="utf-8"))
    coco_split = {}
    for stem, path in origin.items():
        if stem.startswith("coco_"):
            coco_split.setdefault(selection[Path(path).name][0], {})[stem] = Path(path).name

    for split, count, source, scenes, wanted in (
        ("train", args.train, "train", "train", {0: 500, 1: 400, 2: 150, 3: 120, 4: 80, 5: 60, 6: 60, 7: 80}),
        ("hidden", args.test, "test", "val", {0: 70, 1: 70, 3: 30, 4: 20, 5: 20, 6: 15}),
    ):
        photos = sorted((args.data / "images" / source).glob("*.jpg"))
        cutouts, counts = cut_objects(photos, wanted, sam, rng)
        print(split, "cutouts:", {CLASSES[label]: number for label, number in sorted(counts.items())}, flush=True)
        weapons = [item for item in cutouts if item[0] in WEAPONS]
        decoys = [item for item in cutouts if item[0] not in WEAPONS]
        stems = coco_split[scenes]
        covers = coco_occluders(
            outlines, args.coco / "images", set(stems.values()), 600, rng
        )
        backgrounds = [args.data / "images" / scenes / f"{stem}.jpg" for stem in sorted(stems)]
        # A scene that already shows a weapon would teach nothing about the hidden one.
        backgrounds = [path for path in backgrounds if not WEAPONS & {row[0] for row in read_rows(label_path(path))}]
        made = make_set(args.data, split, count, weapons, decoys, covers, backgrounds, rng)
        print(f"{split}: {made} scenes from {len(backgrounds)} backgrounds and {len(covers)} covering objects", flush=True)

    text = (args.data / "data.yaml").read_text(encoding="utf-8")
    (args.data / "hidden.yaml").write_text(
        text.replace("val: images/val", "val: images/hidden").replace("test: images/test", "test: images/hidden"),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
