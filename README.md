# EagleView // Neural Defense Interface

EagleView is a high-performance, neural-accelerated threat detection system designed for real-time identification of harmful objects. Utilizing a dual-engine deep learning architecture (YOLOv3 and YOLOv3-Tiny), EagleView provides robust surveillance and forensic capabilities through a modern, responsive web interface.

## 🚀 Key Features

- **Dual-Engine Neural Core:** Combines a dedicated Weapon Model for high-fidelity detection of guns and rifles with a YOLOv3-Tiny engine optimized for rapid identification of knives and blades.
- **Active Radar (Live Feed):** Real-time, low-latency video stream monitoring with dynamic HUD overlays and instantaneous threat flagging.
- **Deep Forensic Scan:** Static image analysis mode for high-precision pattern recognition on uploaded data samples.
- **Multimodal Alert System:** 
    - **Visual:** Solid red "HARMFUL ITEM DETECTED" banner and high-visibility bounding boxes.
    - **Audio:** High-frequency audio alerts (via `winsound`) triggered upon positive threat identification.
- **EagleView Interface:** A sleek, "Cyber-Defense" themed web dashboard built with FastAPI, providing seamless control over surveillance operations.

## 🛠 Tech Stack

- **Backend:** Python, FastAPI, Uvicorn
- **Computer Vision:** OpenCV (DNN Module), NumPy
- **Neural Networks:** YOLOv3 (Full & Custom Weapon architectures)
- **Frontend:** HTML5, Vanilla CSS3 (Custom Variables/HUD effects), Vanilla JavaScript (ES6+)

## 📁 Project Structure

```text
Harmful Detection Project/
├── app.py                # FastAPI Web Server & API Gateways
├── weapon_detector.py    # Core Neural Engine & Logic
├── requirements.txt      # System Dependencies
├── models/               # Neural Network Configs & Names
├── frontend/             # EagleView Interface Assets (HTML/CSS/JS)
├── assets/               # Sample Test Media
└── start_server.bat      # Quick-launch Automation
```

## ⚙️ Installation

### 1. Environment Setup
Ensure you are using Python 3.11 or 3.12.

```bash
pip install -r requirements.txt
```

### 2. Neural Weights Configuration
For optimal performance, place the following weight files in the `models/` directory (these large files are typically excluded from repositories):
- `weapon.weights`: Dedicated firearms detection model.
- `yolov3-tiny.weights`: Optimized blade and small weapon detection.
- `yolov3.weights`: Standard COCO model for contextual objects.

## 🖥 Usage

### Launching the EagleView Interface
Execute the web server to access the full GUI:
```bash
python app.py
```
Once initialized, navigate to `http://127.0.0.1:8000` in your browser.

### CLI Operation (Core Engine Only)
To run the detection engine directly in a windowed mode without the web interface:
```bash
python weapon_detector.py
```

## 📱 Mobile Integration (IP Webcam)
To use a mobile device as a remote sensor:
1. Install **IP Webcam** (Android) and start the server.
2. Note the provided IP (e.g., `http://192.168.1.15:8080`).
3. In `app.py` or `weapon_detector.py`, update the `cv2.VideoCapture` source to the mobile stream URL (e.g., `http://192.168.1.15:8080/video`).

## 📄 License
This project is licensed under the MIT License.
