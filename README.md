# Harmful Detection Project

This project uses deep learning models (YOLO and MobileNet SSD) to detect weapons and other harmful objects in images and video streams.

## Features
- Real-time weapon detection using YOLOv3 and MobileNet SSD.
- Supports both image and video file inputs.
- High accuracy for weapon detection in various environments.

## Project Structure
- `detection.py`: Main script for real-time video stream detection.
- `detect_image.py`: Script for detecting weapons in static images.
- `models/`: Contains model configuration and weights (see below).
- `assets/`: Sample videos and images for testing.

## Prerequisites
- Python 3.x
- OpenCV (`cv2`)
- NumPy

Install dependencies:
```bash
pip install opencv-python numpy
```

## Model Weights
The weights files are large and are not included in this repository. Please download them and place them in the `models/` directory:
- `yolov3.weights` (236.5 MB)
- `weapon.weights` (234.9 MB)
- `yolov3-tiny.weights` (33.8 MB)
- `MobileNetSSD_deploy.caffemodel` (22.1 MB)

*Note: If you have specific links for these, please add them here.*

## Usage
To run the video detection:
```bash
python detection.py
```

To run detection on an image:
```bash
python detect_image.py
```

## License
MIT License
