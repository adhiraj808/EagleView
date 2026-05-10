import cv2
import numpy as np
import base64
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, HTMLResponse
from weapon_detector import WeaponDetector

app = FastAPI()
detector = WeaponDetector()

app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/")
async def index():
    with open("frontend/index.html", "r") as f:
        return HTMLResponse(content=f.read())

def gen_frames():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while True:
        success, frame = cap.read()
        if not success: break
        
        # Live feed still keeps boxes as it's standard
        processed_frame, _ = detector.process_frame(frame, draw_boxes=True)
        ret, buffer = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ret: continue
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is not None:
        # PER USER REQUEST: No boxes in the image for upload, results given as text
        original_img = img.copy()
        _, detected_items, detections = detector.process_frame(
            img,
            draw_boxes=False,
            return_details=True
        )

        unique_weapons = list(dict.fromkeys(detected_items))

        max_scores_by_weapon = {}
        for detection in detections:
            label = detection["label"]
            confidence = float(detection["confidence"])
            previous = max_scores_by_weapon.get(label)
            if previous is None or confidence > previous:
                max_scores_by_weapon[label] = confidence

        weapon_scores = [
            {
                "label": label,
                "confidence": score,
                "confidence_pct": round(score * 100, 1)
            }
            for label, score in sorted(
                max_scores_by_weapon.items(),
                key=lambda item: item[1],
                reverse=True
            )
        ]
        max_confidence = max((d["confidence"] for d in detections), default=None)
        
        # We still return the image (original) and the detection data
        _, buffer = cv2.imencode('.jpg', original_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return {
            "success": True,
            "image": f"data:image/jpeg;base64,{img_base64}",
            "detected": len(detected_items) > 0,
            "weapons": unique_weapons,
            "weapon_scores": weapon_scores,
            "max_confidence": max_confidence
        }
    return {"success": False, "error": "Invalid image"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
