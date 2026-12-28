"""Build the EagleView training set: download, clean, de-duplicate, merge.

Runs unchanged on Windows and on Google Colab:

    python training/build_dataset.py                    # everything
    python training/build_dataset.py --stage download   # only fetch raw data
    python training/build_dataset.py --stage build      # only rebuild from raw data

Sources used for TRAINING (all allow commercial use, with attribution):
  haris   Turki-Alshuaibi/haris-weapon-detection-dataset-curated   CC BY 4.0
  sohas   ari-dasci/OD-WeaponDetection, Sohas detection set        CC BY-SA 4.0
  open    Google Open Images (guns, blades, scissors)              CC BY 2.0 images, CC BY 4.0 boxes
  coco    COCO 2017 images whose own licence allows commercial use

Sources used for TESTING ONLY (non-commercial licence, never trained on):
  simuletic  four elevated-CCTV samples                            CC BY-NC-SA 4.0

Checked and rejected: Subh775/WeaponDetection. Its boxes do not line up with its images.
"""

import argparse
import io
import json
import os
import random
import re
import struct
import subprocess
import time
import urllib.request
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["Gun", "Blade", "Scissors", "Phone", "Wallet", "Banknote", "Card", "Umbrella"]
CLASS_ID = {name: index for index, name in enumerate(CLASSES)}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

HARIS_REPO = "Turki-Alshuaibi/haris-weapon-detection-dataset-curated"
HARIS_MAP = {0: "Gun", 1: "Blade"}
# ds_1 and ds_3 are copies of the Simuletic CCTV samples: non-commercial, and our independent test
# set. ds_5 is a copy of Sohas without the labels for harmless items. All three were checked by hash.
HARIS_EXCLUDED_PREFIXES = ("ds_1_", "ds_3_", "ds_5_")

SOHAS_URL = "https://github.com/ari-dasci/OD-WeaponDetection.git"
SOHAS_SUBDIR = "Weapons and similar handled objects/Sohas_weapon-Detection-YOLOv5"
SOHAS_MAP = {0: "Gun", 1: "Phone", 2: "Blade", 3: "Wallet", 4: "Banknote", 5: "Card"}

# Class ids per Simuletic sample. None = a harmless look-alike with no class of its own.
SIMULETIC = {
    "cctv-weapon-dataset": {1: "Gun"},
    "cctv-knife-detection-dataset": {1: "Blade"},
    "CCTV_Weapon_Detection_Rifles_vs_Umbrellas": {1: "Gun", 2: "Umbrella"},
    "Weapon_Detection_Dataset_Handgun_vs_BagOfChips": {2: "Gun"},
}

# Hugging Face mirrors of the official files: images.cocodataset.org often runs at a few KB/s.
COCO_ANNOTATIONS = "https://huggingface.co/datasets/merve/coco/resolve/main/annotations/instances_train2017.json"
COCO_IMAGES_ZIP = "https://huggingface.co/datasets/pcuenq/coco-2017-mirror/resolve/main/train2017.zip"
COCO_TARGETS = {"knife": "Blade", "scissors": "Scissors", "cell phone": "Phone", "umbrella": "Umbrella"}
COCO_CAPS = {"Scissors": 700, "Phone": 1000, "Umbrella": 800, "Blade": 600}
# Everyday objects that get mistaken for weapons. Kept as images with no labels.
COCO_LOOKALIKES = ["remote", "baseball bat", "toothbrush", "hair drier", "tennis racket", "skateboard"]
COCO_LOOKALIKE_CAP = 900
# BY, BY-SA, no known copyright restrictions, US government work.
COCO_OPEN_LICENSES = {4, 5, 7, 8}

OPEN_BOXES = "https://storage.googleapis.com/openimages/2018_04/train/train-annotations-bbox.csv"
OPEN_IMAGE = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
OPEN_TARGETS = {
    "/m/0gxl3": "Gun",  # handgun
    "/m/06c54": "Gun",  # rifle
    "/m/06nrc": "Gun",  # shotgun
    "/m/04ctx": "Blade",  # knife
    "/m/058qzx": "Blade",  # kitchen knife
    "/m/02gzp": "Blade",  # dagger
    "/m/06y5r": "Blade",  # sword
    "/m/0c2jj": "Blade",  # axe
    "/m/01lsmm": "Scissors",
}

HASH_SIZE = 16
DUPLICATE_BITS = 10  # of 256


# ---------------------------------------------------------------- download


def download_file(url, target, retries=5):
    if target.exists() and target.stat().st_size > 0:
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            partial.replace(target)
            return True
        except Exception as error:
            if attempt == retries - 1:
                print(f"  failed: {url} ({error})")
            time.sleep(2 ** attempt)
    partial.unlink(missing_ok=True)
    return False


def download_hf(repo, target, **options):
    from huggingface_hub import snapshot_download

    snapshot_download(repo, repo_type="dataset", local_dir=str(target), max_workers=8, **options)


def download_haris(target):
    """Labels come from one git clone: fetching 11,500 tiny files one by one hits the rate limit."""
    labels = target.with_name("haris_labels")
    if not (labels / "data.yaml").exists():
        subprocess.run(
            ["git", "clone", "-q", "--depth", "1", f"https://huggingface.co/datasets/{HARIS_REPO}", str(labels)],
            check=True,
            env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
        )
    unwanted = [f"*/images/{prefix}*" for prefix in HARIS_EXCLUDED_PREFIXES]
    download_hf(HARIS_REPO, target, allow_patterns=["*/images/*"], ignore_patterns=unwanted)


def download_sohas(target, batch_size=150):
    """Fetch only the detection images, in small batches: one 2 GB git transfer often breaks midway."""

    def git(*arguments, **options):
        # Bytes, not text: on Windows text mode adds "\\r" to every line, which git reads as part of the id.
        return subprocess.run(["git", "-C", str(target), *arguments], **options)

    if not (target / ".git").exists():
        subprocess.run(
            ["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", SOHAS_URL, str(target)],
            check=True,
        )
    git("config", "core.longpaths", "true", check=True)
    listing = git("ls-tree", "-r", "HEAD", "--", SOHAS_SUBDIR, "License.md", check=True, capture_output=True).stdout.decode()
    wanted = sorted({line.split()[2] for line in listing.splitlines()})

    def missing():
        environment = {**os.environ, "GIT_NO_LAZY_FETCH": "1"}
        found = git("cat-file", "--batch-check", input="\n".join(wanted).encode(), capture_output=True, env=environment)
        return [line.split()[0] for line in found.stdout.decode().splitlines() if line.endswith(" missing")]

    def fetch(objects):
        command = ["-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "origin", "--no-tags"]
        command += ["--no-write-fetch-head", "--no-auto-gc", "--filter=blob:none", "--stdin"]
        return git(*command, input="\n".join(objects).encode(), capture_output=True).returncode == 0

    for _ in range(8):
        todo = missing()
        if not todo:
            break
        print(f"  sohas: {len(todo)} of {len(wanted)} files to go", flush=True)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(fetch, [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]))
    if missing():
        raise SystemExit("Sohas download is incomplete. Run the script again to continue it.")
    git("sparse-checkout", "set", "--no-cone", f"/{SOHAS_SUBDIR}/", "/License.md", check=True)
    git("checkout", "-q", "HEAD", check=True)
    found = len(list_images(target / SOHAS_SUBDIR))
    if found < 5800:
        raise SystemExit(f"Sohas download is incomplete: {found} of 5859 images. Run the script again.")


def select_coco(coco_dir, seed):
    """Choose COCO images and return {file_name: (split, label_lines)}."""
    selection_path = coco_dir / "selection.json"
    if selection_path.exists():
        return json.loads(selection_path.read_text(encoding="utf-8"))

    annotations = coco_dir / "instances_train2017.json"
    if not download_file(COCO_ANNOTATIONS, annotations):
        raise SystemExit("Could not download the COCO annotations.")
    data = json.loads(annotations.read_text(encoding="utf-8"))

    names = {category["id"]: category["name"] for category in data["categories"]}
    images = {image["id"]: image for image in data["images"] if image["license"] in COCO_OPEN_LICENSES}
    boxes, crowded, lookalikes = {}, set(), set()
    for item in data["annotations"]:
        image = images.get(item["image_id"])
        if image is None:
            continue
        name = names[item["category_id"]]
        if name in COCO_TARGETS:
            if item["iscrowd"]:
                crowded.add(image["id"])
                continue
            x, y, w, h = item["bbox"]
            boxes.setdefault(image["id"], []).append((COCO_TARGETS[name], x, y, w, h))
        elif name in COCO_LOOKALIKES:
            lookalikes.add(image["id"])

    rng = random.Random(seed)
    chosen, per_class = set(), Counter()
    candidates = sorted(set(boxes) - crowded)
    rng.shuffle(candidates)
    for wanted in ("Scissors", "Phone", "Umbrella", "Blade"):  # rarest first
        for image_id in candidates:
            if per_class[wanted] >= COCO_CAPS[wanted]:
                break
            if image_id in chosen:
                continue
            image = images[image_id]
            area = image["width"] * image["height"]
            # Skip images whose only example is a speck that no detector could learn from.
            if any(label == wanted and w * h / area > 0.002 for label, _, _, w, h in boxes[image_id]):
                chosen.add(image_id)
                per_class.update({label for label, *_ in boxes[image_id]})
    empty = sorted(lookalikes - set(boxes) - crowded)
    rng.shuffle(empty)

    selection = {}
    for image_id in sorted(chosen) + empty[:COCO_LOOKALIKE_CAP]:
        image = images[image_id]
        width, height = image["width"], image["height"]
        lines = [
            f"{CLASS_ID[label]} {(x + w / 2) / width:.6f} {(y + h / 2) / height:.6f} {w / width:.6f} {h / height:.6f}"
            for label, x, y, w, h in boxes.get(image_id, [])
        ]
        split = "val" if rng.random() < 0.1 else "train"
        selection[image["file_name"]] = [split, lines]
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    return selection


class RemoteFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, so zipfile can open it without a full download."""

    def __init__(self, url):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
            self.url, self.size = response.url, int(response.headers["Content-Length"])
        self.position = 0

    def fetch(self, start, length, retries=5):
        headers = {"Range": f"bytes={start}-{min(start + length, self.size) - 1}"}
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=60) as response:
                    if response.status != 206:
                        raise OSError("server ignored the byte range")
                    return response.read()
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer):
        if self.position >= self.size or not len(buffer):
            return 0
        data = self.fetch(self.position, len(buffer))
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def fetch_zip_member(remote, info, target):
    if target.exists() and target.stat().st_size == info.file_size:
        return True
    try:
        # 30-byte local header, then name and extra field (the extra field can differ from the index).
        blob = remote.fetch(info.header_offset, 30 + len(info.filename) + 1024 + info.compress_size)
        name_length, extra_length = struct.unpack("<HH", blob[26:30])
        start = 30 + name_length + extra_length
        data = blob[start : start + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        if zlib.crc32(data) != info.CRC:
            raise OSError("checksum mismatch")
        target.write_bytes(data)
        return True
    except Exception as error:
        print(f"  failed: {info.filename} ({error})")
        return False


def download_coco(coco_dir, seed, workers):
    (coco_dir / "images").mkdir(parents=True, exist_ok=True)
    selection = select_coco(coco_dir, seed)
    remote = RemoteFile(COCO_IMAGES_ZIP)
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20)) as archive:
        members = {Path(info.filename).name: info for info in archive.infolist()}
    jobs = [(remote, members[name], coco_dir / "images" / name) for name in selection if name in members]
    with ThreadPoolExecutor(workers) as pool:
        ok = sum(pool.map(lambda job: fetch_zip_member(*job), jobs))
    print(f"  coco: {ok}/{len(selection)} images")


def select_open(target, workers):
    """Read the 1.2 GB box list in pieces, keeping only weapon rows. Returns {image id: label rows}."""
    selection_path = target / "selection.json"
    if selection_path.exists():
        return json.loads(selection_path.read_text(encoding="utf-8"))
    remote = RemoteFile(OPEN_BOXES)
    piece, tail = 16 << 20, 400
    wanted = [code.encode() for code in OPEN_TARGETS]

    def read(start):
        # A piece owns every line that begins inside it.
        blob = remote.fetch(max(0, start - 1), piece + tail + 1)
        lines, kept = blob.split(b"\n"), []
        position = max(0, start - 1)
        for index, line in enumerate(lines):
            begins = position
            position += len(line) + 1
            if (index == 0 and start > 0) or not start <= begins < start + piece:
                continue
            if any(code in line for code in wanted):
                kept.append(line.decode().split(","))
        return kept

    with ThreadPoolExecutor(min(workers, 8)) as pool:
        rows = [row for part in pool.map(read, range(0, remote.size, piece)) for row in part]
    selection, rejected = {}, set()
    for image_id, _, code, _, x1, x2, y1, y2, _, _, group, depiction, _ in rows:
        if code not in OPEN_TARGETS:
            continue
        if group == "1" or depiction == "1":  # a pile under one box, or a drawing
            rejected.add(image_id)
            continue
        x1, x2, y1, y2 = map(float, (x1, x2, y1, y2))
        box = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        line = " ".join([str(CLASS_ID[OPEN_TARGETS[code]]), *(f"{value:.6f}" for value in box)])
        selection.setdefault(image_id, []).append(line)
    selection = {key: lines for key, lines in sorted(selection.items()) if key not in rejected}
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    return selection


def download_open(target, workers):
    target.mkdir(parents=True, exist_ok=True)
    selection = select_open(target, workers)
    jobs = [(OPEN_IMAGE.format(key), target / "images" / f"{key}.jpg") for key in selection]
    (target / "images").mkdir(exist_ok=True)
    with ThreadPoolExecutor(workers * 2) as pool:
        ok = sum(pool.map(lambda job: download_file(*job, retries=3), jobs))
    print(f"  open: {ok}/{len(jobs)} images")


def download_all(raw, seed, workers):
    print("Downloading (finished files are skipped on a re-run)...")
    jobs = {
        "haris": lambda: download_haris(raw / "haris"),
        "sohas": lambda: download_sohas(raw / "sohas"),
        "coco": lambda: download_coco(raw / "coco", seed, workers),
        "open": lambda: download_open(raw / "open", workers),
    }
    for name in SIMULETIC:
        jobs[name] = lambda name=name: download_hf(f"Simuletic/{name}", raw / "simuletic" / name)
    with ThreadPoolExecutor(4) as pool:
        futures = {name: pool.submit(job) for name, job in jobs.items()}
        for name, future in futures.items():
            future.result()
            print(f"  {name}: done")


# ------------------------------------------------------------------- build


def read_labels(path, class_map):
    """Return cleaned YOLO rows. Polygon rows become boxes; broken rows are dropped."""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            values = [float(value) for value in line.split()]
        except ValueError:
            continue
        if len(values) < 5 or int(values[0]) not in class_map:
            continue
        if len(values) == 5:
            x, y, w, h = values[1:]
            x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        elif len(values) >= 7 and len(values) % 2 == 1:
            xs, ys = values[1::2], values[2::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        else:
            continue
        x1, y1, x2, y2 = (min(1.0, max(0.0, value)) for value in (x1, y1, x2, y2))
        if x2 - x1 < 0.002 or y2 - y1 < 0.002:
            continue
        label = CLASS_ID[class_map[int(values[0])]]
        rows.append(f"{label} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    return sorted(set(rows))


def is_validation(group):
    """Send about a tenth of the groups to validation, the same ones on every run."""
    return zlib.crc32(group.encode()) % 10 == 0


def list_images(folder):
    return sorted(path for path in folder.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def collect(raw, seed):
    """List every image as (priority, source, split, path, label_rows). Lower priority wins ties."""
    records = []
    for name, class_map in SIMULETIC.items():
        root = raw / "simuletic" / name
        labels = {path.stem: path for path in root.rglob("labels/*.txt")}
        for image in list_images(root):
            if image.parent.name == "images" and image.stem in labels:
                records.append((0, "simuletic", "cctv", image, read_labels(labels[image.stem], class_map)))

    sohas = raw / "sohas" / SOHAS_SUBDIR / "obj_train_data"
    for part in ("test", "train"):
        for image in list_images(sohas / "images" / part):
            label = sohas / "labels" / part / f"{image.stem}.txt"
            if not label.exists():
                continue
            photo = re.fullmatch(r"(pistol|knife|smartphone|monedero|billete|tarjeta)_(\d+)", image.stem)
            if photo and part == "test":
                split, priority = "test", 1
            else:
                # Other names are video frames. The original split has frames of one video on both sides,
                # so none go to the test set. Photos taken one after another also stay together.
                group = f"{photo[1]}{int(photo[2]) // 50}" if photo else re.sub(r"\d+", "", image.stem)
                split, priority = ("val", 2) if is_validation(group) else ("train", 4)
            records.append((priority, "sohas", split, image, read_labels(label, SOHAS_MAP)))

    haris = raw / "haris"
    for part, priority in (("val", 2), ("train", 6)):
        for image in list_images(haris / part / "images"):
            if image.name.startswith(HARIS_EXCLUDED_PREFIXES):
                continue
            label = raw / "haris_labels" / part / "labels" / f"{image.stem}.txt"
            if label.exists():
                records.append((priority, "haris", part, image, read_labels(label, HARIS_MAP)))

    selection = select_coco(raw / "coco", seed)
    for name, (split, lines) in selection.items():
        image = raw / "coco" / "images" / name
        if image.exists():
            records.append((3 if split == "val" else 5, "coco", split, image, lines))
    for key, lines in json.loads((raw / "open" / "selection.json").read_text(encoding="utf-8")).items():
        image = raw / "open" / "images" / f"{key}.jpg"
        if image.exists():
            split, priority = ("val", 3) if is_validation(key) else ("train", 5)
            records.append((priority, "open", split, image, lines))
    records.sort(key=lambda record: (record[0], str(record[3])))
    return records


def read_image(path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)  # non-ASCII safe on Windows


def difference_hash(gray):
    small = cv2.resize(gray, (HASH_SIZE + 1, HASH_SIZE), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1]).view(np.uint64)


def hash_image(path):
    try:
        gray = read_image(path, cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if gray is None:
            return None
        return difference_hash(gray), difference_hash(gray[:, ::-1])
    except (cv2.error, OSError, ValueError):
        return None


def find_duplicates(records, hashes):
    """Drop an image when a higher-priority one is nearly identical, mirrored or not."""
    plain = np.stack([item[0] for item in hashes])
    mirrored = np.stack([item[1] for item in hashes])
    keep = np.ones(len(records), dtype=bool)
    dropped = Counter()
    for index in range(len(records)):
        if not keep[index]:
            continue
        rest = plain[index + 1:]
        distance = np.minimum(
            np.bitwise_count(rest ^ plain[index]).sum(axis=1),
            np.bitwise_count(rest ^ mirrored[index]).sum(axis=1),
        )
        for other in np.flatnonzero(distance <= DUPLICATE_BITS) + index + 1:
            if keep[other]:
                keep[other] = False
                dropped[f"{records[other][1]}/{records[other][2]} matches {records[index][1]}/{records[index][2]}"] += 1
    return keep, dropped


def write_sample(job):
    record, number, output, max_side = job
    _, source, split, path, rows = record
    image = read_image(path)
    if image is None:
        return None
    scale = max_side / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    group = path.parent.parent.name if source == "simuletic" else source
    stem = f"{group}_{number:05d}"
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return None
    encoded.tofile(str(output / "images" / split / f"{stem}.jpg"))
    (output / "labels" / split / f"{stem}.txt").write_text("\n".join(rows), encoding="utf-8")
    return stem, source, split, str(path), [int(row.split()[0]) for row in rows]


def write_yaml(path, root, train, val, test):
    lines = [f"path: {root.resolve().as_posix()}", f"train: images/{train}", f"val: images/{val}", f"test: images/{test}"]
    lines += ["names:"] + [f"  {index}: {name}" for index, name in enumerate(CLASSES)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(raw, output, seed, workers, max_side):
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} already exists. Pass a new --output, or remove that folder first.")
    records = collect(raw, seed)
    print(f"Found {len(records)} labelled images. Looking for duplicates...")
    with ThreadPoolExecutor(workers) as pool:
        hashes = list(pool.map(hash_image, [record[3] for record in records]))
    unreadable = sum(item is None for item in hashes)
    pairs = [(record, item) for record, item in zip(records, hashes) if item is not None]
    records, hashes = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    keep, dropped = find_duplicates(records, hashes)
    records = [record for record, wanted in zip(records, keep) if wanted]

    for split in ("train", "val", "test", "cctv"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)
    print(f"Writing {len(records)} images...")
    jobs = [(record, number, output, max_side) for number, record in enumerate(records)]
    with ThreadPoolExecutor(workers) as pool:
        written = [item for item in pool.map(write_sample, jobs) if item]

    summary = {
        "classes": CLASSES,
        "unreadable": unreadable,
        "duplicates_dropped": dict(dropped.most_common()),
        "images": dict(Counter(f"{split}/{source}" for _, source, split, _, _ in written)),
        "empty_images": dict(Counter(split for _, _, split, _, ids in written if not ids)),
        "boxes": {
            split: {
                CLASSES[index]: count
                for index, count in sorted(
                    Counter(i for _, _, part, _, ids in written if part == split for i in ids).items()
                )
            }
            for split in ("train", "val", "test", "cctv")
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "sources.json").write_text(
        json.dumps({stem: origin for stem, _, _, origin, _ in written}, indent=0), encoding="utf-8"
    )
    write_yaml(output / "data.yaml", output, "train", "val", "test")
    write_yaml(output / "cctv.yaml", output, "train", "cctv", "cctv")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["all", "download", "build"], default="all")
    parser.add_argument("--raw", type=Path, default=Path("training/datasets/raw"))
    parser.add_argument("--output", type=Path, default=Path("training/datasets/eagleview"))
    parser.add_argument("--max-side", type=int, default=1280, help="Shrink larger images to this.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.raw.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "download"):
        download_all(args.raw, args.seed, max(args.workers, 16))
    if args.stage in ("all", "build"):
        build(args.raw, args.output, args.seed, args.workers, args.max_side)


if __name__ == "__main__":
    main()
