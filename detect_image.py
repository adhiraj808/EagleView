import os
import cv2
import numpy as np

# ==========================================================
# 1. SETUP PATHS
# Uses the same YOLOv3 model files we downloaded earlier.
# ==========================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
weights_path = os.path.join(script_dir, "models", "yolov3.weights")
cfg_path = os.path.join(script_dir, "models", "yolov3.cfg")
names_path = os.path.join(script_dir, "models", "coco.names")

# ==========================================================
# 2. INITIALIZE YOLOv3
# ==========================================================
if not (os.path.exists(weights_path) and os.path.exists(cfg_path)):
    print(f"Error: Model files not found at {weights_path}")
    print("Run detection.py first to download them or ensure they are in the models folder.")
    exit()

with open(names_path, "r") as f:
    classes = [line.strip() for line in f.readlines()]

net = cv2.dnn.readNet(weights_path, cfg_path)
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

def detect_on_image(image_path):
    # Load the image
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found.")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print("Error: Could not decode image.")
        return

    height, width, _ = frame.shape

    # PRE-PROCESSING
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    class_ids, confidences, boxes = [], [], []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            
            if confidence > 0.2: # 20% Confidence threshold
                center_x, center_y = int(detection[0] * width), int(detection[1] * height)
                w, h = int(detection[2] * width), int(detection[3] * height)
                x, y = int(center_x - w / 2), int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Non-Maximum Suppression
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.2, 0.4)
    
    harmful_objects = ["knife", "scissors", "baseball bat", "gun", "handgun", "rifle"]

    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            conf_score = f"{int(confidences[i]*100)}%"
            
            if label in harmful_objects:
                # RED BOX for weapons
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
                cv2.putText(frame, f"DANGER: {label.upper()} ({conf_score})", (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                # GREEN BOX for others
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} ({conf_score})", (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Show the result
    cv2.imshow("Image Detection Result", frame)
    print("Image processed. Press any key on the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ==========================================================
# 3. RUN TEST
# Change "test_image.jpg" to the name of your image file.
# ==========================================================
if __name__ == "__main__":
    # Use an image from the assets folder for testing
    image_to_test = os.path.join(script_dir, "assets", "ss3.png") 
    detect_on_image(image_to_test)
