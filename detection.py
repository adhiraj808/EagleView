import os
import cv2
import numpy as np
import winsound
import threading

# ==========================================================
# 0. ALARM SYSTEM
# ==========================================================
alarm_busy = False
def play_alarm(label):
    global alarm_busy
    if not alarm_busy:
        alarm_busy = True
        winsound.Beep(500, 1500) 
        alarm_busy = False

# ==========================================================
# 1. SETUP & MODEL INITIALIZATION
# ==========================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
weights_path = os.path.join(script_dir, "models", "weapon.weights") 
cfg_path = os.path.join(script_dir, "models", "weapon.cfg")
names_path = os.path.join(script_dir, "models", "weapon.names")

with open(names_path, "r") as f:
    classes = [line.strip() for line in f.readlines()]

net = cv2.dnn.readNet(weights_path, cfg_path)
output_layers = [net.getLayerNames()[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

# ==========================================================
# 2. DETECTION FUNCTION
# ==========================================================
def detect_weapons(frame, confidence_threshold=0.2):
    h, w, _ = frame.shape
    blob = cv2.dnn.blobFromImage(frame, 2/255.0, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)
    
    boxes, confidences, class_ids = [], [], []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > confidence_threshold:
                center_x = int(detection[0] * w)
                center_y = int(detection[1] * h)
                box_w = int(detection[2] * w)
                box_h = int(detection[3] * h)
                x = int(center_x - box_w / 2)
                y = int(center_y - box_h / 2)
                boxes.append([x, y, box_w, box_h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
    return boxes, confidences, class_ids

# ==========================================================
# 3. SOURCE SELECTION & PROCESSING
# ==========================================================
# Set cam_source to:
# - os.path.join(script_dir, "assets", "ss3.png") (for image)
# - "http://192.168.1.XX:8080/video" (for IP Webcam)
# - 0 (for built-in laptop webcam)
cam_source = os.path.join(script_dir, "assets", "ss1.png") 

is_video = isinstance(cam_source, int) or (isinstance(cam_source, str) and (cam_source.startswith("http") or cam_source.endswith(".mp4") or cam_source.endswith(".avi")))

cap = cv2.VideoCapture(cam_source) if is_video else None

print("Starting system...")

while True:
    if is_video:
        ret, original_frame = cap.read()
        if not ret: 
            print("Failed to grab frame from video source."); break
    else:
        original_frame = cv2.imread(cam_source)
        if original_frame is None: print(f"Error: Could not read '{cam_source}'"); exit()

    # --- PASS 1: Whole image scan ---
    boxes, confidences, class_ids = detect_weapons(original_frame)

    # --- PASS 2: Scan the other half if needed ---
    if len(boxes) > 0:
        first_box_center_x = boxes[0][0] + boxes[0][2] / 2
        h, w, _ = original_frame.shape
        
        if first_box_center_x < w / 2:
            slice_frame, offset_x = original_frame[:, w//2:], w // 2
        else:
            slice_frame, offset_x = original_frame[:, :w//2], 0
            
        slice_boxes, slice_confidences, slice_class_ids = detect_weapons(slice_frame, 0.15)
        
        # --- DUPLICATE CHECK ---
        for i, s_box in enumerate(slice_boxes):
            is_duplicate = False
            adjusted_x = s_box[0] + offset_x
            
            for main_box in boxes:
                # Check horizontal distance between box centers
                dist_x = abs((adjusted_x + s_box[2]/2) - (main_box[0] + main_box[2]/2))
                if dist_x < main_box[2] * 0.5: # If they overlap significantly
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                s_box[0] += offset_x 
                boxes.append(s_box)
                confidences.append(slice_confidences[i])
                class_ids.append(slice_class_ids[i])

    # --- Final Drawing ---
    # Non-Maximum Suppression (removes close duplicates)
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=0.15, nms_threshold=0.4)

    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            accuracy = f"{int(confidences[i]*100)}%"
            
            # Draw final tight boxes
            cv2.rectangle(original_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(original_frame, f"{label}: {accuracy}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            threading.Thread(target=play_alarm, args=(label,), daemon=True).start()

        cv2.rectangle(original_frame, (0,0), (original_frame.shape[1], 50), (0,0,255), -1)
        cv2.putText(original_frame, "!!! WEAPON(S) DETECTED !!!", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("Weapon Detection System", original_frame)
    
    # Logic to exit
    if not is_video:
        print("Image processed. Press any key on the window to exit.")
        cv2.waitKey(0)
        break
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("System stopped by user.")
        break

if cap: cap.release()
cv2.destroyAllWindows()
