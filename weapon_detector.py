import os
import cv2
import numpy as np
import winsound
import threading
import time

# ==========================================================
# 0. ALARM SYSTEM
# ==========================================================
alarm_busy = False
def play_alarm(label):
    global alarm_busy
    if not alarm_busy:
        alarm_busy = True
        winsound.Beep(500, 1000) 
        alarm_busy = False

class WeaponDetector:
    def __init__(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # ENGINE 1: Dedicated Weapon Model (Guns, Rifles)
        self.w_weights = os.path.join(script_dir, "models", "weapon.weights")
        self.w_cfg = os.path.join(script_dir, "models", "weapon.cfg")
        with open(os.path.join(script_dir, "models", "weapon.names"), "r") as f:
            self.w_classes = [line.strip() for line in f.readlines()]
        self.w_net = cv2.dnn.readNet(self.w_weights, self.w_cfg)

        # ENGINE 2: Tiny COCO Model (Knives, Scissors)
        self.t_weights = os.path.join(script_dir, "models", "yolov3-tiny.weights")
        self.t_cfg = os.path.join(script_dir, "models", "yolov3-tiny.cfg")
        with open(os.path.join(script_dir, "models", "coco.names"), "r") as f:
            self.t_classes = [line.strip() for line in f.readlines()]
        self.t_net = cv2.dnn.readNet(self.t_weights, self.t_cfg)

        # Optimization
        for net in [self.w_net, self.t_net]:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        self.w_layers = [self.w_net.getLayerNames()[i - 1] for i in self.w_net.getUnconnectedOutLayers().flatten()]
        self.t_layers = [self.t_net.getLayerNames()[i - 1] for i in self.t_net.getUnconnectedOutLayers().flatten()]

    def run_detection(self, net, layers, frame, threshold=0.3, scale=1/255.0):
        h, w, _ = frame.shape
        blob = cv2.dnn.blobFromImage(frame, scale, (416, 416), (0, 0, 0), True, crop=False)
        net.setInput(blob)
        outs = net.forward(layers)
        boxes, confs, ids = [], [], []
        for out in outs:
            for det in out:
                scores = det[5:]
                class_id = np.argmax(scores)
                conf = scores[class_id]
                if conf > threshold:
                    center_x, center_y = int(det[0] * w), int(det[1] * h)
                    bw, bh = int(det[2] * w), int(det[3] * h)
                    boxes.append([int(center_x - bw/2), int(center_y - bh/2), bw, bh])
                    confs.append(float(conf))
                    ids.append(class_id)
        return boxes, confs, ids

    def process_frame(self, frame, draw_boxes=True, return_details=False):
        all_boxes, all_confs, all_labels = [], [], []

        # 1. Run Weapon Engine
        w_boxes, w_confs, w_ids = self.run_detection(self.w_net, self.w_layers, frame, 0.3, 2/255.0)
        for b, c, i in zip(w_boxes, w_confs, w_ids):
            all_boxes.append(b)
            all_confs.append(c)
            all_labels.append(self.w_classes[i])

        # 2. Run Tiny Engine for Knives
        t_boxes, t_confs, t_ids = self.run_detection(self.t_net, self.t_layers, frame, 0.3, 1/255.0)
        for b, c, i in zip(t_boxes, t_confs, t_ids):
            label = self.t_classes[i].lower()
            if label in ["knife", "scissors"]:
                all_boxes.append(b)
                all_confs.append(c)
                all_labels.append(label.capitalize())

        # 3. Clean up overlapping boxes
        indices = cv2.dnn.NMSBoxes(all_boxes, all_confs, 0.3, 0.4)
        
        detected_items = []
        detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                label = all_labels[i]
                detected_items.append(label)
                x, y, w, h = all_boxes[i]
                confidence = float(all_confs[i])

                detections.append({
                    "label": label,
                    "confidence": confidence,
                    "confidence_pct": round(confidence * 100, 1),
                    "bbox": {
                        "x": int(x),
                        "y": int(y),
                        "w": int(w),
                        "h": int(h)
                    }
                })
                
                if draw_boxes:
                    acc = f"{int(all_confs[i]*100)}%"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
                    cv2.putText(frame, f"{label}: {acc}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    threading.Thread(target=play_alarm, args=(label,), daemon=True).start()

            if draw_boxes and len(detected_items) > 0:
                cv2.rectangle(frame, (0,0), (frame.shape[1], 50), (0,0,255), -1)
                cv2.putText(frame, "!!! HARMFUL ITEM DETECTED !!!", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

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

        processed, _, detections = detector.process_frame(frame, return_details=True)

        now_second = int(time.time())
        current_labels = tuple(sorted(d["label"] for d in detections))
        should_log = False

        if current_labels != last_labels:
            should_log = True
        elif detections and now_second != last_log_second:
            should_log = True

        if should_log:
            if detections:
                summary = ", ".join(
                    f"{d['label']} ({d['confidence_pct']:.1f}%)" for d in detections
                )
                print(f"[DETECTION] {summary}")
            elif last_labels:
                print("[DETECTION] Clear")

            last_labels = current_labels
            last_log_second = now_second

        cv2.imshow("Dual Engine Test", processed)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
