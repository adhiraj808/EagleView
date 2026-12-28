import os
import threading
import time

import cv2
import numpy as np
import winsound

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


alarm_lock = threading.Lock()


def play_alarm(label):
    del label
    if not alarm_lock.acquire(blocking=False):
        return
    try:
        winsound.Beep(500, 1000)
    finally:
        alarm_lock.release()


class WeaponDetector:
    def __init__(self):
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.image_recheck_confidence = 0.55
        self.tile_grid = 3
        self.tile_overlap = 0.25
        self.fine_tuned_weights = os.path.join(self.script_dir, "models", "eagleview_weapon.pt")
        self.fine_tuned_confidence = 0.25
        self.fine_tuned_model = None
        self.use_fine_tuned_live = os.environ.get("EAGLEVIEW_FINE_TUNED_LIVE", "0") == "1"
        self.engines = [
            self._load_engine(
                name="weapon-core",
                weights_name="weapon.weights",
                cfg_name="weapon.cfg",
                classes_name="weapon.names",
                threshold=0.30,
                scale=2 / 255.0,
            ),
            self._load_engine(
                name="blade-core",
                weights_name="yolov3-tiny.weights",
                cfg_name="yolov3-tiny.cfg",
                classes_name="coco.names",
                threshold=0.28,
                scale=1 / 255.0,
                allowed_labels={"knife", "scissors"},
                label_map={"knife": "Knife", "scissors": "Scissors"},
            ),
        ]
        if YOLO is not None and os.path.exists(self.fine_tuned_weights):
            self.fine_tuned_model = YOLO(self.fine_tuned_weights)

    def _require_file(self, *parts):
        path = os.path.join(self.script_dir, *parts)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing model file: {path}")
        return path

    def _load_engine(
        self,
        name,
        weights_name,
        cfg_name,
        classes_name,
        threshold,
        scale,
        allowed_labels=None,
        label_map=None,
    ):
        weights_path = self._require_file("models", weights_name)
        cfg_path = self._require_file("models", cfg_name)
        classes_path = self._require_file("models", classes_name)

        with open(classes_path, "r") as file:
            classes = [line.strip() for line in file if line.strip()]

        net = cv2.dnn.readNet(weights_path, cfg_path)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        return {
            "name": name,
            "net": net,
            "layers": [
                net.getLayerNames()[i - 1]
                for i in net.getUnconnectedOutLayers().flatten()
            ],
            "classes": classes,
            "threshold": threshold,
            "scale": scale,
            "allowed_labels": set(allowed_labels or ()),
            "label_map": dict(label_map or {}),
            "input_size": (416, 416),
        }

    def _clip_box(self, x, y, w, h, frame_w, frame_h):
        x1 = max(0, min(int(x), frame_w - 1))
        y1 = max(0, min(int(y), frame_h - 1))
        x2 = max(x1 + 1, min(int(x + w), frame_w))
        y2 = max(y1 + 1, min(int(y + h), frame_h))
        return x1, y1, x2 - x1, y2 - y1

    def _box_iou(self, box_a, box_b):
        ax1 = box_a["x"]
        ay1 = box_a["y"]
        ax2 = ax1 + box_a["w"]
        ay2 = ay1 + box_a["h"]
        bx1 = box_b["x"]
        by1 = box_b["y"]
        bx2 = bx1 + box_b["w"]
        by2 = by1 + box_b["h"]

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0

        intersection = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        area_a = box_a["w"] * box_a["h"]
        area_b = box_b["w"] * box_b["h"]
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    def _box_overlap_ratio(self, box_a, box_b):
        ax1 = box_a["x"]
        ay1 = box_a["y"]
        ax2 = ax1 + box_a["w"]
        ay2 = ay1 + box_a["h"]
        bx1 = box_b["x"]
        by1 = box_b["y"]
        bx2 = bx1 + box_b["w"]
        by2 = by1 + box_b["h"]

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0

        intersection = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        smaller_area = min(box_a["w"] * box_a["h"], box_b["w"] * box_b["h"])
        return intersection / smaller_area if smaller_area > 0 else 0.0

    def _run_engine(self, engine, frame):
        frame_h, frame_w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame,
            engine["scale"],
            engine["input_size"],
            (0, 0, 0),
            swapRB=True,
            crop=False,
        )
        engine["net"].setInput(blob)
        outputs = engine["net"].forward(engine["layers"])

        detections = []
        for output in outputs:
            for raw_detection in output:
                scores = raw_detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence < engine["threshold"]:
                    continue

                raw_label = engine["classes"][class_id].strip().lower()
                if engine["allowed_labels"] and raw_label not in engine["allowed_labels"]:
                    continue

                center_x = int(raw_detection[0] * frame_w)
                center_y = int(raw_detection[1] * frame_h)
                box_w = int(raw_detection[2] * frame_w)
                box_h = int(raw_detection[3] * frame_h)
                x = center_x - box_w // 2
                y = center_y - box_h // 2
                x, y, box_w, box_h = self._clip_box(x, y, box_w, box_h, frame_w, frame_h)

                detections.append(
                    {
                        "label": engine["label_map"].get(raw_label, raw_label.title()),
                        "confidence": confidence,
                        "confidence_pct": round(confidence * 100, 1),
                        "bbox": {"x": x, "y": y, "w": box_w, "h": box_h},
                        "source": engine["name"],
                    }
                )

        return detections

    def _apply_clahe(self, frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        enhanced_l = self.clahe.apply(l_channel)
        enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    def _collect_detections(self, frame, origin=(0, 0), variant="original", use_fine_tuned=True):
        collected = []
        offset_x, offset_y = origin

        if use_fine_tuned and self.fine_tuned_model is not None:
            for detection in self._run_fine_tuned_model(frame):
                collected.append(
                    {
                        **detection,
                        "bbox": {
                            "x": detection["bbox"]["x"] + offset_x,
                            "y": detection["bbox"]["y"] + offset_y,
                            "w": detection["bbox"]["w"],
                            "h": detection["bbox"]["h"],
                        },
                        "variant": variant,
                    }
                )

        for engine in self.engines:
            for detection in self._run_engine(engine, frame):
                mapped_detection = {
                    **detection,
                    "bbox": {
                        "x": detection["bbox"]["x"] + offset_x,
                        "y": detection["bbox"]["y"] + offset_y,
                        "w": detection["bbox"]["w"],
                        "h": detection["bbox"]["h"],
                    },
                    "variant": variant,
                }
                collected.append(mapped_detection)
        return collected

    def _run_fine_tuned_model(self, frame):
        if self.fine_tuned_model is None:
            return []

        results = self.fine_tuned_model.predict(
            source=frame,
            conf=self.fine_tuned_confidence,
            iou=0.45,
            imgsz=640,
            verbose=False,
            device="cpu",
        )
        detections = []
        for result in results:
            names = result.names
            for box in result.boxes:
                confidence = float(box.conf.item())
                class_id = int(box.cls.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bbox_x = int(max(0, round(x1)))
                bbox_y = int(max(0, round(y1)))
                bbox_w = int(max(1, round(x2 - x1)))
                bbox_h = int(max(1, round(y2 - y1)))
                raw_label = str(names[class_id]).strip()
                detections.append(
                    {
                        "label": raw_label.title(),
                        "confidence": confidence,
                        "confidence_pct": round(confidence * 100, 1),
                        "bbox": {
                            "x": bbox_x,
                            "y": bbox_y,
                            "w": bbox_w,
                            "h": bbox_h,
                        },
                        "source": "eagleview-fine-tuned",
                    }
                )
        return detections

    def _run_tiled_scan(self, frame, variant="original", use_fine_tuned=True):
        frame_h, frame_w = frame.shape[:2]
        tile_w = max(1, frame_w // self.tile_grid)
        tile_h = max(1, frame_h // self.tile_grid)
        pad_x = int(tile_w * self.tile_overlap)
        pad_y = int(tile_h * self.tile_overlap)

        detections = []
        for grid_y in range(self.tile_grid):
            for grid_x in range(self.tile_grid):
                x1 = max(0, grid_x * tile_w - pad_x)
                y1 = max(0, grid_y * tile_h - pad_y)
                x2 = min(frame_w, (grid_x + 1) * tile_w + pad_x)
                y2 = min(frame_h, (grid_y + 1) * tile_h + pad_y)
                tile = frame[y1:y2, x1:x2]
                detections.extend(
                    self._collect_detections(
                        tile,
                        origin=(x1, y1),
                        variant=f"{variant}-tile-{grid_x}-{grid_y}",
                        use_fine_tuned=use_fine_tuned,
                    )
                )
        return detections

    def _needs_image_recheck(self, detections):
        if not detections:
            return True
        max_confidence = max(detection["confidence"] for detection in detections)
        return max_confidence < self.image_recheck_confidence

    def _merge_detections(self, detections):
        if not detections:
            return []

        kept = []
        for label in sorted({detection["label"] for detection in detections}):
            label_detections = [d for d in detections if d["label"] == label]
            boxes = [
                [
                    detection["bbox"]["x"],
                    detection["bbox"]["y"],
                    detection["bbox"]["w"],
                    detection["bbox"]["h"],
                ]
                for detection in label_detections
            ]
            confidences = [float(detection["confidence"]) for detection in label_detections]
            indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.01, 0.35)
            if len(indices) == 0:
                continue
            for index in indices.flatten():
                kept.append(label_detections[int(index)])

        kept.sort(key=lambda detection: detection["confidence"], reverse=True)

        merged = []
        for detection in kept:
            if any(
                self._box_iou(detection["bbox"], saved["bbox"]) > 0.45
                or self._box_overlap_ratio(detection["bbox"], saved["bbox"]) > 0.60
                for saved in merged
            ):
                continue
            merged.append(detection)

        return merged

    def _scan_image(self, frame, profile):
        use_fine_tuned = profile == "image" or self.use_fine_tuned_live
        detections = self._collect_detections(frame, variant="original", use_fine_tuned=use_fine_tuned)
        if profile != "image":
            return self._merge_detections(detections)

        enhanced_frame = None
        if self._needs_image_recheck(detections):
            enhanced_frame = self._apply_clahe(frame)
            detections.extend(
                self._collect_detections(
                    enhanced_frame,
                    variant="clahe",
                    use_fine_tuned=use_fine_tuned,
                )
            )

        if self._needs_image_recheck(detections):
            detections.extend(
                self._run_tiled_scan(
                    frame,
                    variant="original",
                    use_fine_tuned=use_fine_tuned,
                )
            )

        if self._needs_image_recheck(detections):
            if enhanced_frame is None:
                enhanced_frame = self._apply_clahe(frame)
            detections.extend(
                self._run_tiled_scan(
                    enhanced_frame,
                    variant="clahe",
                    use_fine_tuned=use_fine_tuned,
                )
            )

        return self._merge_detections(detections)

    def process_frame(self, frame, draw_boxes=True, return_details=False, profile="live"):
        detections = self._scan_image(frame, profile=profile)
        detected_items = [detection["label"] for detection in detections]

        if draw_boxes and detections:
            for detection in detections:
                x = detection["bbox"]["x"]
                y = detection["bbox"]["y"]
                w = detection["bbox"]["w"]
                h = detection["bbox"]["h"]
                label = detection["label"]
                confidence_pct = detection["confidence_pct"]

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
                cv2.putText(
                    frame,
                    f"{label}: {confidence_pct:.0f}%",
                    (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            threading.Thread(target=play_alarm, args=(detections[0]["label"],), daemon=True).start()
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 255), -1)
            cv2.putText(
                frame,
                "!!! HARMFUL ITEM DETECTED !!!",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
            )

        if return_details:
            return frame, detected_items, detections
        return frame, detected_items


if __name__ == "__main__":
    detector = WeaponDetector()
    cap = cv2.VideoCapture(0)
    last_log_second = -1
    last_labels = ()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed, _, detections = detector.process_frame(
            frame,
            return_details=True,
            profile="live",
        )

        now_second = int(time.time())
        current_labels = tuple(sorted(detection["label"] for detection in detections))
        should_log = False

        if current_labels != last_labels:
            should_log = True
        elif detections and now_second != last_log_second:
            should_log = True

        if should_log:
            if detections:
                summary = ", ".join(
                    f"{detection['label']} ({detection['confidence_pct']:.1f}%)"
                    for detection in detections
                )
                print(f"[DETECTION] {summary}")
            elif last_labels:
                print("[DETECTION] Clear")

            last_labels = current_labels
            last_log_second = now_second

        cv2.imshow("Dual Engine Test", processed)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
