"""Server logic tests. They use a stand-in model, so no GPU or weights are needed."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as server  # noqa: E402
from detector import Detector, join_pieces, merge  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from memory import Memory  # noqa: E402

BOX = [0.1, 0.1, 0.4, 0.4]


class ColourEmbedder:
    """Describes a crop by its average colour, which is enough to tell test items apart."""

    model = "stand-in"

    def load(self):
        pass

    def __call__(self, crops):
        vectors = np.array([crop.reshape(-1, 3).mean(axis=0) + 1 for crop in crops], np.float32)
        vectors -= vectors.mean(axis=1, keepdims=True)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)


class StandInDetector:
    model = None

    def __init__(self):
        self.found = []

    def load(self):
        pass

    def info(self):
        return {"ready": True, "device": "test", "classes": [], "metrics": None}

    def detect(self, image, thorough=True):
        items = [dict(item) for item in self.found]
        return [item for item in items if item["confidence"] >= 0.25], items, 1.0


def found(label, level, confidence, box=BOX):
    return {"label": label, "title": label, "level": level, "confidence": confidence, "box": list(box)}


def photo(colour=(0, 0, 255)):
    image = np.full((200, 200, 3), 127, np.uint8)
    image[20:80, 20:80] = colour
    return cv2.imencode(".png", image)[1].tobytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "detector", StandInDetector())
    monkeypatch.setattr(server, "memory", Memory(tmp_path / "memory.db", ColourEmbedder()))
    server.recent_images.clear()
    return TestClient(server.app)


def scan(client, data=None):
    return client.post("/api/scan", files={"file": ("photo.png", data or photo())})


def save(client, scan_id, name="Prop", verdict="safe", box=BOX):
    return client.post("/api/items", json={"scan_id": scan_id, "box": box, "name": name, "verdict": verdict})


def test_weapon_makes_the_photo_harmful(client):
    server.detector.found = [found("Phone", "safe", 0.9, [0.6, 0.6, 0.9, 0.9]), found("Gun", "harmful", 0.8)]
    result = scan(client).json()
    assert result["verdict"] == "harmful"
    assert [item["label"] for item in result["detections"]] == ["Gun", "Phone"]


def test_nothing_found_is_safe_and_logged(client):
    assert scan(client).json()["verdict"] == "safe"
    assert client.get("/api/scans").json()[0]["summary"] == "Nothing recognised"


def test_unreadable_file_is_refused(client):
    assert scan(client, b"not a photo").status_code == 415


def test_saved_harmful_item_is_recognised_when_the_model_misses_it(client):
    server.detector.found = [found("Card", "safe", 0.1)]
    first = scan(client).json()
    assert first["detections"] == []
    assert save(client, first["id"], "Blade card", "harmful").status_code == 200
    again = scan(client).json()
    assert again["verdict"] == "harmful"
    assert again["detections"][0]["remembered"]["name"] == "Blade card"
    assert client.get("/api/items").json()[0]["times_seen"] == 1


def test_saved_safe_item_never_silences_a_weapon(client):
    server.detector.found = [found("Gun", "harmful", 0.9)]
    save(client, scan(client).json()["id"], "Toy", "safe")
    assert scan(client).json()["verdict"] == "check"


def test_other_items_are_not_confused_with_a_saved_one(client):
    server.detector.found = [found("Phone", "safe", 0.9)]
    save(client, scan(client).json()["id"], "Red thing", "harmful")
    result = scan(client, photo((255, 0, 0))).json()
    assert result["verdict"] == "safe"
    assert "remembered" not in result["detections"][0]


def test_same_name_adds_an_angle_and_forget_removes_all(client):
    scan_id = scan(client).json()["id"]
    save(client, scan_id, "Prop")
    item = save(client, scan_id, "prop", "harmful").json()
    assert len(item["views"]) == 2 and item["verdict"] == "harmful"
    assert client.get(f"/api/pictures/views/{item['views'][0]}").headers["content-type"] == "image/jpeg"
    assert client.delete(f"/api/items/{item['id']}").status_code == 200
    assert client.get("/api/items").json() == []
    assert client.get(f"/api/pictures/views/{item['views'][0]}").status_code == 404


def test_bad_item_requests_are_refused(client):
    scan_id = scan(client).json()["id"]
    assert save(client, 999).status_code == 410
    assert save(client, scan_id, "   ").status_code == 422
    assert save(client, scan_id, box=[0.5, 0.5, 0.2, 0.9]).status_code == 422


def test_items_survive_a_restart(tmp_path):
    path = tmp_path / "memory.db"
    image = cv2.imdecode(np.frombuffer(photo(), np.uint8), 1)
    Memory(path, ColourEmbedder()).remember(image, BOX, "Prop", "safe")
    assert Memory(path, ColourEmbedder()).match(image, [BOX])[0]["name"] == "Prop"


def test_live_socket_answers_each_frame(client):
    server.detector.found = [found("Knife", "harmful", 0.7)]
    with client.websocket_connect("/api/live") as socket:
        socket.send_bytes(photo())
        assert socket.receive_json()["verdict"] == "harmful"
        socket.send_bytes(b"broken")
        assert "error" in socket.receive_json()


class VagueModel:
    """Claims the whole picture unless the picture has a border, like a real close-up check."""

    def __init__(self, inside):
        self.inside = inside
        self.names = ("Gun",)

    def detect(self, image, thorough):
        height, width = image.shape[:2]
        if (image[0, 0] == 114).all():
            return [("Gun", 0.8, box) for box in self.inside]
        return [("Gun", 0.9, (0, 0, width, height))]


@pytest.mark.parametrize(("inside", "expected"), [([], []), ([(70, 80, 130, 120)], [[0.2, 0.3, 0.8, 0.7]])])
def test_box_around_the_whole_photo_is_relocated_or_dropped(inside, expected):
    detector = Detector()
    detector.old = VagueModel(inside)
    detections, _, _ = detector.detect(np.zeros((100, 100, 3), np.uint8))
    assert [item["box"] for item in detections] == expected
    assert all(item["title"] == "Harmful object" for item in detections)


def test_merge_drops_pieces_but_keeps_neighbours():
    kept = merge(
        [
            ("Gun", 0.9, (0, 0, 100, 100)),
            ("Gun", 0.6, (0, 0, 50, 100)),
            ("Phone", 0.5, (2, 2, 100, 100)),
            ("Knife", 0.7, (200, 0, 260, 40)),
        ]
    )
    assert [(label, score) for label, score, _ in kept] == [("Gun", 0.9), ("Knife", 0.7)]


def test_pieces_of_a_cut_object_become_one_box():
    left, right = ("Gun", 0.6, (0, 0, 60, 40)), ("Gun", 0.9, (45, 0, 100, 40))
    assert join_pieces([], [left, right]) == [("Gun", 0.9, (0, 0, 100, 40))]
    # A complete find keeps its own box and takes the higher confidence.
    assert join_pieces([("Gun", 0.5, (0, 0, 98, 40))], [left, right]) == [("Gun", 0.9, (0, 0, 98, 40))]


def test_separate_or_different_objects_are_not_joined():
    pieces = [("Gun", 0.9, (0, 0, 40, 40)), ("Gun", 0.8, (60, 0, 100, 40)), ("Phone", 0.7, (10, 0, 50, 40))]
    assert sorted(join_pieces([], pieces)) == sorted(pieces)
