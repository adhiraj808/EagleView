"""EagleView web server: photo checks, live camera checks, and the item memory."""

import asyncio
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from detector import Detector, ModelMissing, box_overlap, decode_image
from memory import Memory

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
MAX_UPLOAD = 25 * 1024 * 1024
RANK = {"safe": 0, "check": 1, "harmful": 2}

detector = Detector()
memory = Memory()
recent_images = OrderedDict()  # scan id -> image, so a result can be named without a second upload
recent_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_):
    def warm_up():
        for name, load in (("detection model", detector.load), ("item memory", memory.embed.load)):
            try:
                load()
            except Exception as error:
                print(f"[EagleView] {name} not loaded: {error}")

    threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(title="EagleView", lifespan=lifespan)


def apply_memory(image, detections, proposals):
    """Attach remembered items to detections, and surface remembered items the model missed."""
    candidates = sorted(proposals, key=lambda item: -item["confidence"])[:12]
    # A match on the photo as a whole has no position, so it is listed without a box.
    whole = {"label": "Whole photo", "title": "Whole photo", "level": "safe", "confidence": 0.0, "box": None}
    try:
        matches = memory.match(image, [item["box"] for item in candidates] + [[0.0, 0.0, 1.0, 1.0]])
    except Exception as error:
        print(f"[EagleView] item memory unavailable: {error}")
        return detections
    shown = list(detections)
    for item, match in zip(candidates + [whole], matches):
        if match is None:
            continue
        is_shown = any(item is other for other in shown)
        if item is whole and any(other.get("remembered", {}).get("id") == match["id"] for other in shown):
            continue
        item["remembered"] = match
        if match["verdict"] == "harmful":
            item["level"] = "harmful"
        elif item["level"] == "harmful":
            # Never let a saved "safe" silently hide something the model sees as a weapon.
            item["level"] = "check"
        elif is_shown:
            item["level"] = "safe"
        covered = item["box"] and any(
            other["box"] and box_overlap(item["box"], other["box"])[0] > 0.6 for other in shown
        )
        if not is_shown and not covered:
            shown.append(item)
    return shown


def verdict_of(detections):
    return max((item["level"] for item in detections), key=RANK.get, default="safe")


def summarise(detections):
    names = [item["remembered"]["name"] if "remembered" in item else item["title"] for item in detections]
    return ", ".join(dict.fromkeys(names)) or "Nothing recognised"


def scan(image, file_name):
    detections, proposals, elapsed = detector.detect(image)
    detections = apply_memory(image, detections, proposals)
    detections.sort(key=lambda item: (-RANK[item["level"]], -item["confidence"]))
    memory.mark_seen(item["remembered"]["id"] for item in detections if "remembered" in item)
    verdict = verdict_of(detections)
    scan_id = memory.add_scan(image, file_name, verdict, summarise(detections))
    with recent_lock:
        recent_images[scan_id] = image
        while len(recent_images) > 8:
            recent_images.popitem(last=False)
    return {"id": scan_id, "verdict": verdict, "detections": detections, "ms": elapsed}


@app.get("/api/status")
def status():
    return {**detector.info(), "memory_ready": memory.embed.model is not None}


@app.post("/api/scan")
def scan_photo(file: UploadFile = File(...)):
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "This photo is larger than 25 MB. Choose a smaller one.")
    image = decode_image(data)
    if image is None:
        raise HTTPException(415, "This file can't be read as a photo. Use a JPG, PNG, WebP or BMP.")
    try:
        return scan(image, file.filename or "Photo")
    except ModelMissing as error:
        raise HTTPException(503, str(error)) from error


@app.websocket("/api/live")
async def live(socket: WebSocket):
    """The browser sends one JPEG per message and gets one JSON result back."""
    await socket.accept()
    try:
        while True:
            image = decode_image(await socket.receive_bytes())
            if image is None:
                await socket.send_json({"error": "Unreadable frame."})
                continue
            try:
                detections, _, elapsed = await run_in_threadpool(detector.detect, image, False)
            except ModelMissing as error:
                await socket.send_json({"error": str(error)})
                break
            await socket.send_json({"verdict": verdict_of(detections), "detections": detections, "ms": elapsed})
        await socket.close()
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass


class NewItem(BaseModel):
    scan_id: int
    box: tuple[float, float, float, float]
    name: str = Field(min_length=1, max_length=60)
    verdict: Literal["harmful", "safe"]


@app.get("/api/items")
def list_items():
    return memory.items()


@app.post("/api/items")
def save_item(item: NewItem):
    with recent_lock:
        image = recent_images.get(item.scan_id)
    if image is None:
        raise HTTPException(410, "This scan is no longer open. Scan the photo again, then save the item.")
    x1, y1, x2, y2 = item.box
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise HTTPException(422, "The marked area is outside the photo.")
    name = " ".join(item.name.split())
    if not name:
        raise HTTPException(422, "Give the item a name.")
    try:
        return memory.remember(image, item.box, name, item.verdict)
    except ImportError as error:
        raise HTTPException(503, "Saving items needs PyTorch and timm, which are not installed yet.") from error


@app.delete("/api/items/{item_id}")
def delete_item(item_id: int):
    if not memory.forget(item_id):
        raise HTTPException(404, "This item was already removed.")
    return {"ok": True}


@app.get("/api/scans")
def list_scans():
    return memory.scans()


@app.delete("/api/scans")
def clear_scans():
    memory.clear_scans()
    return {"ok": True}


@app.get("/api/pictures/{table}/{row_id}")
def picture(table: Literal["views", "scans"], row_id: int):
    data = memory.picture(table, row_id)
    if data is None:
        raise HTTPException(404, "Picture not found.")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@app.get("/")
def index():
    page = FRONTEND_DIST / "index.html"
    if not page.exists():
        return HTMLResponse(
            "<h1>The interface is not built yet</h1><p>Run <code>npm install</code> and "
            "<code>npm run build</code> in the <code>frontend</code> folder, then reload.</p>",
            status_code=503,
        )
    return FileResponse(page)


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
