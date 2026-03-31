# Weapon Detection System

This project uses deep learning models (YOLOv3 and MobileNet SSD) to detect weapons and other harmful objects in real-time video streams and images.

## Features
- **Real-time Detection:** High-speed weapon detection using YOLOv3-tiny and MobileNet SSD.
- **Visual Alerts:** A solid red banner at the top of the screen during danger, highlighting harmful objects in red boxes.
- **Audio Alarm:** Continuous fast beep alert using `winsound` as long as a weapon is visible.
- **Smart Filtering:** Highlights safe objects (like people, bottles, and chairs) in green boxes while ignoring them for alerts.
- **Dynamic Pathing:** The script is built to run from any directory using absolute path management.

## Project Evolution
Originally starting from a broken state with outdated MobileNetSSD models and dead URLs, the project has been systematically upgraded:
1. **Foundation Fixed:** Dynamic pathing and corrupted file checks were implemented.
2. **Model Upgrade:** Switched to **YOLOv3-tiny** for improved speed and accuracy, specifically tuned for detecting guns, knives, and rifles.
3. **UI/UX:** Added high-intensity visual and audio alerts for danger while maintaining a "safe" status for common objects.
4. **Autonomous Setup:** The system handles its own dependencies and model verification, with sensitivity tuned to ensure high detection reliability.

## Project Structure
- `weapon_detector.py`: Main script for real-time video stream and image detection.
- `models/`: Configuration and names files for YOLO and MobileNet models.
- `assets/`: Sample videos and images for testing.
- `requirements.txt`: Python package dependencies.

## Prerequisites
- Python 3.x(x= 11 or 12)
- OpenCV (`cv2`)
- NumPy

Install dependencies:
```bash
pip install -r requirements.txt
```

## Model Weights
For best performance, the required weights files should be placed in the `models/` directory. These are large files and are excluded from this repository for efficiency:
- `yolov3.weights` (236.5 MB)
- `weapon.weights` (234.9 MB)
- `yolov3-tiny.weights` (33.8 MB)
- `MobileNetSSD_deploy.caffemodel` (22.1 MB)

## Usage
To run the main detection system:
```bash
python weapon_detector.py
```

## Camera Setup
This project supports multiple video sources, including local webcams and mobile devices.

### Using a Mobile Device (IP Webcam)
To use your Android smartphone as a wireless camera feed:
1. Install the **IP Webcam** app from the Google Play Store.
2. Open the app and tap **Start server** at the bottom.
3. Note the IP address displayed on your phone's screen (e.g., `http://192.168.1.15:8080`).
4. In `weapon_detector.py`, update the `cam_source` variable:
   ```python
   # Replace with your phone's IP address followed by /video
   cam_source = "http://192.168.1.15:8080/video"
   ```

### Using a Local Webcam
To use your laptop's built-in camera or a USB webcam, set `cam_source` to `0`:
```python
cam_source = 0
```

## License
MIT License
