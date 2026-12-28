"""Remembers items the user has named, and past scans, in a local SQLite file.

Each item can hold several views (photos from different angles). A new object is compared
with every stored view using DINOv2 image features, so no retraining is needed.
"""

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

DB_PATH = Path(__file__).resolve().parent / "data" / "memory.db"
EMBED_MODEL = "vit_small_patch14_dinov2.lvd142m"
EMBED_SIZE = 224
# Cosine similarity needed to call two photos the same item. Measured on the training photos: at 0.80
# different kinds of item never match, about 9% of different items of the same kind still do, and the
# same item still matches in 96-100% of cases when tilted, dimmed or mirrored.
MATCH_MIN = 0.80
TURNS = 4  # every view is stored at 0, 90, 180 and 270 degrees, because a turned item matches poorly
MAX_SCANS = 200

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    verdict TEXT NOT NULL CHECK (verdict IN ('harmful', 'safe')),
    times_seen INTEGER NOT NULL DEFAULT 0,
    created TEXT NOT NULL,
    last_seen TEXT
);
CREATE TABLE IF NOT EXISTS views (
    id INTEGER PRIMARY KEY,
    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    embedding BLOB NOT NULL,
    thumb BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY,
    created TEXT NOT NULL,
    file_name TEXT NOT NULL,
    verdict TEXT NOT NULL,
    summary TEXT NOT NULL,
    thumb BLOB NOT NULL
);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def thumbnail(image, side):
    scale = side / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()


def crop(image, box, margin=0.08):
    """Cut out a 0-1 box with a small margin around it."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    pad_x, pad_y = (x2 - x1) * margin, (y2 - y1) * margin
    left, top = int(max(0, x1 - pad_x) * width), int(max(0, y1 - pad_y) * height)
    right, bottom = int(np.ceil(min(1, x2 + pad_x) * width)), int(np.ceil(min(1, y2 + pad_y) * height))
    return image[top:max(bottom, top + 1), left:max(right, left + 1)]


class Embedder:
    """Turns image crops into unit vectors. The weights (about 90 MB) are fetched once and cached."""

    def __init__(self):
        self.model = None
        self.lock = threading.Lock()

    def load(self):
        with self.lock:
            if self.model is not None:
                return
            import timm
            import torch

            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            model = timm.create_model(EMBED_MODEL, pretrained=True, num_classes=0, img_size=EMBED_SIZE)
            self.model = model.eval().to(self.device)

    def __call__(self, crops):
        self.load()
        batch = []
        for image in crops:
            # Pad to a square: stretching would make the same item look different per angle.
            height, width = image.shape[:2]
            side = max(height, width)
            canvas = np.full((side, side, 3), 127, np.uint8)
            top, left = (side - height) // 2, (side - width) // 2
            canvas[top:top + height, left:left + width] = image
            resized = cv2.resize(canvas, (EMBED_SIZE, EMBED_SIZE), interpolation=cv2.INTER_AREA)
            batch.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        pixels = np.stack(batch).astype(np.float32) / 255
        pixels = (pixels - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        tensor = self.torch.from_numpy(pixels.astype(np.float32).transpose(0, 3, 1, 2)).to(self.device)
        with self.lock, self.torch.inference_mode():
            features = self.torch.nn.functional.normalize(self.model(tensor), dim=1)
        return features.float().cpu().numpy()


class Memory:
    def __init__(self, path=DB_PATH, embedder=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.embed = embedder or Embedder()
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self._reload()

    def _reload(self):
        rows = self.db.execute("SELECT item_id, embedding FROM views").fetchall()
        self.view_items = [row["item_id"] for row in rows for _ in range(TURNS)]
        turns = [np.frombuffer(row["embedding"], np.float32).reshape(TURNS, -1) for row in rows]
        self.vectors = np.concatenate(turns) if rows else None

    # ------------------------------------------------------------ items

    def match(self, image, boxes):
        """For each box return the remembered item it matches, or None."""
        with self.lock:
            if self.vectors is None or not boxes:
                return [None] * len(boxes)
        features = self.embed([crop(image, box) for box in boxes])
        with self.lock:
            if self.vectors is None:
                return [None] * len(boxes)
            matches = []
            for scores in features @ self.vectors.T:
                best = int(scores.argmax())
                if scores[best] < MATCH_MIN:
                    matches.append(None)
                    continue
                item = self.db.execute("SELECT * FROM items WHERE id = ?", (self.view_items[best],)).fetchone()
                matches.append(
                    {
                        "id": item["id"],
                        "name": item["name"],
                        "verdict": item["verdict"],
                        "times_seen": item["times_seen"],
                        "last_seen": item["last_seen"] or item["created"],
                        "similarity": round(float(scores[best]), 3),
                    }
                )
            return matches

    def mark_seen(self, item_ids):
        with self.lock, self.db:
            self.db.executemany(
                "UPDATE items SET times_seen = times_seen + 1, last_seen = ? WHERE id = ?",
                [(now(), item_id) for item_id in set(item_ids)],
            )

    def remember(self, image, box, name, verdict):
        """Save a view. An existing name gains another angle and takes the new verdict."""
        view = crop(image, box)
        vectors = self.embed([np.rot90(view, turn).copy() for turn in range(TURNS)]).astype(np.float32)
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO items (name, verdict, created) VALUES (?, ?, ?) "
                "ON CONFLICT (name) DO UPDATE SET verdict = excluded.verdict",
                (name, verdict, now()),
            )
            item_id = self.db.execute("SELECT id FROM items WHERE name = ?", (name,)).fetchone()["id"]
            self.db.execute(
                "INSERT INTO views (item_id, embedding, thumb) VALUES (?, ?, ?)",
                (item_id, vectors.tobytes(), thumbnail(view, 240)),
            )
            self._reload()
        return next(item for item in self.items() if item["id"] == item_id)

    def items(self):
        with self.lock:
            views = {}
            for row in self.db.execute("SELECT id, item_id FROM views ORDER BY id"):
                views.setdefault(row["item_id"], []).append(row["id"])
            rows = self.db.execute("SELECT * FROM items ORDER BY id DESC").fetchall()
            return [{**dict(row), "views": views.get(row["id"], [])} for row in rows]

    def forget(self, item_id):
        with self.lock, self.db:
            removed = self.db.execute("DELETE FROM items WHERE id = ?", (item_id,)).rowcount
            self._reload()
            return bool(removed)

    # ------------------------------------------------------------ scans

    def add_scan(self, image, file_name, verdict, summary):
        with self.lock, self.db:
            cursor = self.db.execute(
                "INSERT INTO scans (created, file_name, verdict, summary, thumb) VALUES (?, ?, ?, ?, ?)",
                (now(), file_name[:200], verdict, summary, thumbnail(image, 320)),
            )
            self.db.execute("DELETE FROM scans WHERE id <= ?", (cursor.lastrowid - MAX_SCANS,))
            return cursor.lastrowid

    def scans(self):
        with self.lock:
            rows = self.db.execute(
                "SELECT id, created, file_name, verdict, summary FROM scans ORDER BY id DESC"
            ).fetchall()
            return [dict(row) for row in rows]

    def clear_scans(self):
        with self.lock, self.db:
            self.db.execute("DELETE FROM scans")

    def picture(self, table, row_id):
        query = {"views": "SELECT thumb FROM views WHERE id = ?", "scans": "SELECT thumb FROM scans WHERE id = ?"}
        with self.lock:
            row = self.db.execute(query[table], (row_id,)).fetchone()
            return row["thumb"] if row else None
