"""Object detection with the trained EagleView YOLO model."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "models"
WEIGHTS = MODELS_DIR / "eagleview.pt"
METRICS = MODELS_DIR / "eagleview_metrics.json"

# What finding each class means. Anything not listed is treated as safe.
CLASS_LEVEL = {"Gun": "harmful", "Rifle": "harmful", "Knife": "harmful", "Blade": "harmful", "Scissors": "harmful"}
# Shown for every harmful class: whether it is harmful matters more than its exact type.
HARMFUL_TITLE = "Harmful object"

# A weapon at or above SURE is reported as harmful, between UNSURE and SURE as "check".
# Chosen on 900 validation photos, never on the test photos. Choose them again after new training.
SURE = 0.40
UNSURE = 0.15
SAFE_MIN = 0.35
# Weaker boxes are never shown, but are still compared with remembered items.
PROPOSAL_MIN = 0.05
# A box covering more of the picture than this has usually not located anything.
TOO_BIG = 0.6


class ModelMissing(RuntimeError):
    pass


def box_overlap(a, b):
    """Return (intersection over union, intersection over the smaller box)."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0, 0.0
    inter = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter), inter / min(area_a, area_b)


def merge(found):
    """Keep the strongest box per object. `found` is [(label, confidence, (x1, y1, x2, y2))]."""
    kept = []
    for item in sorted(found, key=lambda entry: -entry[1]):
        for other in kept:
            iou, inside = box_overlap(item[2], other[2])
            # Tiles cut objects into pieces, so a same-label box mostly inside another is a piece.
            if iou > 0.55 or (item[0] == other[0] and inside > 0.75):
                break
        else:
            kept.append(item)
    return kept


def join_pieces(whole, pieces):
    """Fit objects that were cut by the edge of a zoomed-in tile back together.

    `whole` holds complete finds, `pieces` the cut ones. A piece on a complete object of the same
    kind only passes on its confidence. Other pieces that overlap are joined into one box.
    """
    whole, loose = list(whole), []
    for name, score, box in sorted(pieces, key=lambda entry: -entry[1]):
        for index, (other, other_score, other_box) in enumerate(whole):
            if name == other and other_score >= UNSURE and box_overlap(box, other_box)[1] > 0.6:
                whole[index] = (other, max(score, other_score), other_box)
                break
        else:
            loose.append((name, score, box))
    joined = []
    for name, score, box in loose:
        # Joining can bring a box into contact with another one, so repeat until nothing overlaps.
        while True:
            touching = [item for item in joined if item[0] == name and box_overlap(box, item[2])[1] > 0.1]
            if not touching:
                break
            joined = [item for item in joined if item not in touching]
            score = max(score, *(item[1] for item in touching))
            boxes = [box, *(item[2] for item in touching)]
            box = (
                min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)
            )
        joined.append((name, score, box))
    return whole + joined


class OldDetector:
    """The original YOLOv3 engine, used only until backend/models/eagleview.pt exists."""

    names = ("Gun", "Rifle", "Knife", "Scissors")

    def __init__(self):
        from weapon_detector import WeaponDetector

        self.engine = WeaponDetector()
        cv2.setNumThreads(-1)  # importing ultralytics limits OpenCV to one thread, which is 4x slower here

    def detect(self, image, thorough):
        profile = "image" if thorough else "live"
        _, _, hits = self.engine.process_frame(image, draw_boxes=False, return_details=True, profile=profile)
        return [
            (hit["label"], hit["confidence"], (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]))
            for hit in hits
            for b in [hit["bbox"]]
        ]


class Detector:
    def __init__(self, weights=WEIGHTS):
        self.weights = Path(weights)
        self.model = None
        self.old = None
        self.device = "cpu"
        self.half = False
        self.lock = threading.Lock()
        # The GPU needs seconds of preparation for every new input size, again in every new thread.
        # One thread and one input size mean this happens only once, while loading.
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector")

    def load(self):
        if self.model is not None or self.old is not None:
            return
        if not self.weights.exists():
            try:
                self.old = OldDetector()
            except Exception as error:
                raise ModelMissing(
                    f"No trained model at {self.weights}. Train one with training/train.py or the Colab notebook."
                ) from error
            return
        import torch
        from ultralytics import YOLO

        self.half = torch.cuda.is_available()
        self.device = 0 if self.half else "cpu"
        self.device_name = torch.cuda.get_device_name(0) if self.half else "CPU"
        model = YOLO(str(self.weights))
        blank = np.zeros((640, 640, 3), np.uint8)
        for images in ([blank], [blank] * 4):  # a whole photo, and its four tiles
            self.worker.submit(self._run, model, images, 640).result()
        self.model = model

    def info(self):
        metrics = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else None
        names = self.model.names.values() if self.model else self.old.names if self.old else []
        return {
            "ready": bool(names),
            "old_model": self.old is not None,
            "device": self.device_name if self.model else "CPU" if self.old else None,
            "classes": [{"name": name, "level": CLASS_LEVEL.get(name, "safe")} for name in names],
            "metrics": metrics,
        }

    def _run(self, model, images, size):
        # rect=False pads every picture to the same square.
        return model.predict(
            images, imgsz=size, rect=False, conf=PROPOSAL_MIN, device=self.device, half=self.half, verbose=False
        )

    def _predict(self, images, size):
        results = self.worker.submit(self._run, self.model, images, size).result()
        output = []
        for result in results:
            boxes = result.boxes
            output.append(
                [
                    (self.model.names[int(label)], float(score), tuple(float(v) for v in box))
                    for label, score, box in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
                ]
            )
        return output

    def _find(self, image, size, thorough=False):
        if self.old:
            with self.lock:
                return self.old.detect(image, thorough)
        return self._predict([image], size)[0]

    def _locate(self, image, found, size):
        """Replace boxes that cover most of the picture with ones that sit on the object.

        The picture is searched again with a wide empty border. A real close-up is then found
        inside the border with a proper box. A vague "somewhere in here" guess is not, and is dropped.
        """
        height, width = image.shape[:2]

        def share(box):
            return (min(box[2], width) - max(box[0], 0)) * (min(box[3], height) - max(box[1], 0)) / (width * height)

        placed = [item for item in found if share(item[2]) <= TOO_BIG]
        if len(placed) == len(found):
            return placed
        y, x = height // 2, width // 2
        padded = cv2.copyMakeBorder(image, y, y, x, x, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        for label, score, (x1, y1, x2, y2) in self._find(padded, size):
            box = (x1 - x, y1 - y, x2 - x, y2 - y)
            sticks_out = max(-box[0] / width, -box[1] / height, box[2] / width - 1, box[3] / height - 1)
            if sticks_out < 0.05 and share(box) < 0.95:
                placed.append((label, score, box))
        return placed

    @staticmethod
    def _tiles(height, width):
        """Four overlapping crops, so small far-away objects get more pixels."""
        tile_h, tile_w = int(height * 0.6), int(width * 0.6)
        for y in (0, height - tile_h):
            for x in (0, width - tile_w):
                yield x, y, x + tile_w, y + tile_h

    def detect(self, image, thorough=True, size=640):
        """Return (detections, proposals, milliseconds). Boxes are 0-1 fractions of the image."""
        self.load()
        started = time.perf_counter()
        height, width = image.shape[:2]
        found = self._locate(image, self._find(image, size, thorough), size)
        if self.model and thorough and max(height, width) >= 900:
            tiles = list(self._tiles(height, width))
            crops = [np.ascontiguousarray(image[y1:y2, x1:x2]) for x1, y1, x2, y2 in tiles]
            pieces = []
            for (x1, y1, x2, y2), crop, hits in zip(tiles, crops, self._predict(crops, size)):
                for name, score, b in self._locate(crop, hits, size):
                    box = (b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1)
                    # Only the edges inside the photo cut objects.
                    is_cut = (
                        (x1 > 0 and box[0] < x1 + 4) or (y1 > 0 and box[1] < y1 + 4)
                        or (x2 < width and box[2] > x2 - 4) or (y2 < height and box[3] > y2 - 4)
                    )
                    (pieces if is_cut else found).append((name, score, box))
            found = join_pieces(found, pieces)
        elapsed = (time.perf_counter() - started) * 1000

        detections, proposals = [], []
        for name, score, box in merge(found):
            level = CLASS_LEVEL.get(name, "safe")
            item = {
                "label": name,
                "title": HARMFUL_TITLE if level == "harmful" else name,
                "level": level,
                "confidence": round(score, 4),
                "box": [
                    round(max(0.0, min(1.0, value / limit)), 5)
                    for value, limit in zip(box, (width, height, width, height))
                ],
            }
            proposals.append(item)
            if level == "safe":
                if score >= SAFE_MIN:
                    detections.append(item)
            elif score >= UNSURE:
                if level == "harmful" and score < SURE:
                    item["level"] = "check"
                detections.append(item)
        return detections, proposals, round(elapsed, 1)


def decode_image(data):
    """Decode uploaded bytes to BGR, honouring the phone's rotation tag. None if not an image."""
    if not data:
        return None
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
