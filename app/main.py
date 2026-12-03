"""
AI Multi-Threat Real-Time Surveillance – FastAPI backend.
Supports browser webcam (WebSocket), video upload, and demo mode.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.requests import Request

from .detectors import Detection, MultiThreatDetector
from .model_manager import get_bundle

# ---------------------------------------------------------------------------
# Logging & paths
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("main")

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
SNAPSHOT_DIR = BASE_DIR / "snapshots"
DEMO_DIR = BASE_DIR / "demo"
STATIC_DIR = BASE_DIR / "static"
TEMPLATE_DIR = BASE_DIR / "templates"

for d in (UPLOAD_DIR, SNAPSHOT_DIR, DEMO_DIR, STATIC_DIR, TEMPLATE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Multi-Threat Surveillance",
    description="Real-time fire, weapon, person, fall & anomaly detection",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOT_DIR)), name="snapshots")
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

# Global detector instance (one per process – Railway uses 1 worker)
detector = MultiThreatDetector()
alert_history: List[Dict[str, Any]] = []
MAX_HISTORY = 100

# Active WebSocket clients for broadcasting alerts
ws_clients: List[WebSocket] = []


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class ConfigUpdate(BaseModel):
    conf_threshold: Optional[float] = None
    enable_person: Optional[bool] = None
    enable_fire: Optional[bool] = None
    enable_weapon: Optional[bool] = None
    enable_fall: Optional[bool] = None
    enable_bag: Optional[bool] = None


class HealthResponse(BaseModel):
    status: str
    models_ready: bool
    has_fire_model: bool
    has_weapon_model: bool
    uptime_seconds: float
    history_count: int


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
START_TIME = time.time()


@app.on_event("startup")
async def startup_event():
    logger.info("=== AI Surveillance starting ===")
    try:
        bundle = get_bundle()
        logger.info(
            "Models loaded | fire=%s weapon=%s",
            bundle.has_fire_model,
            bundle.has_weapon_model,
        )
        # Generate a tiny synthetic demo frame so "Test All" always works
        _ensure_demo_assets()
    except Exception as e:
        logger.exception("Startup model load failed (will retry on first request): %s", e)


def _ensure_demo_assets():
    """Create a simple synthetic test image if no demo video exists."""
    demo_img = DEMO_DIR / "synthetic_test.jpg"
    if not demo_img.exists():
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        # Fake "person"
        cv2.rectangle(img, (200, 120), (320, 400), (0, 200, 0), -1)
        cv2.putText(img, "DEMO PERSON", (205, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        # Fake fire-ish orange blob
        cv2.circle(img, (500, 350), 60, (0, 100, 255), -1)
        cv2.putText(img, "FIRE ZONE", (450, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.imwrite(str(demo_img), img)
        logger.info("Created synthetic demo image")


# ---------------------------------------------------------------------------
# Routes – HTML
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health", response_model=HealthResponse)
async def health():
    bundle = get_bundle()
    return HealthResponse(
        status="ok",
        models_ready=bundle.ready,
        has_fire_model=bundle.has_fire_model,
        has_weapon_model=bundle.has_weapon_model,
        uptime_seconds=round(time.time() - START_TIME, 1),
        history_count=len(alert_history),
    )


@app.get("/api/status")
async def api_status():
    bundle = get_bundle()
    return {
        "models_ready": bundle.ready,
        "has_fire_model": bundle.has_fire_model,
        "has_weapon_model": bundle.has_weapon_model,
        "config": {
            "conf_threshold": detector.conf,
            "enable_person": detector.enable_person,
            "enable_fire": detector.enable_fire,
            "enable_weapon": detector.enable_weapon,
            "enable_fall": detector.enable_fall,
            "enable_bag": detector.enable_bag,
        },
        "history": alert_history[-20:],
        "uptime": round(time.time() - START_TIME, 1),
    }


@app.post("/api/config")
async def update_config(cfg: ConfigUpdate):
    updates = cfg.dict(exclude_none=True)
    detector.set_config(**updates)
    return {"ok": True, "config": updates}


@app.get("/api/history")
async def get_history(limit: int = 50):
    return alert_history[-limit:]


@app.delete("/api/history")
async def clear_history():
    alert_history.clear()
    return {"ok": True}


# ---------------------------------------------------------------------------
# Snapshot helper
# ---------------------------------------------------------------------------
def _save_snapshot(frame: np.ndarray, label: str) -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
    fname = f"{ts}_{label}_{uuid.uuid4().hex[:6]}.jpg"
    path = SNAPSHOT_DIR / fname
    cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return f"/snapshots/{fname}"


def _record_alerts(result, source: str = "live"):
    if not result.alerts:
        return
    for alert_msg in result.alerts:
        entry = {
            "id": uuid.uuid4().hex,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "message": alert_msg,
            "source": source,
            "fps": round(result.fps, 1),
            "detections": [
                {
                    "label": d.label,
                    "confidence": round(d.confidence, 3),
                    "threat_level": d.threat_level,
                    "bbox": d.bbox,
                    "track_id": d.track_id,
                }
                for d in result.detections
                if d.threat_level != "info"
            ],
        }
        # Snapshot of the annotated frame
        try:
            entry["snapshot"] = _save_snapshot(result.annotated_frame, "alert")
        except Exception:
            entry["snapshot"] = None
        alert_history.append(entry)
        if len(alert_history) > MAX_HISTORY:
            del alert_history[0 : len(alert_history) - MAX_HISTORY]


# ---------------------------------------------------------------------------
# WebSocket – live browser webcam frames
# ---------------------------------------------------------------------------
@app.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket):
    await websocket.accept()
    ws_clients.append(websocket)
    logger.info("WebSocket client connected (%d total)", len(ws_clients))
    try:
        while True:
            # Expect base64 JPEG from browser
            data = await websocket.receive_text()
            if data.startswith("config:"):
                # Optional runtime config push: config:{"conf_threshold":0.4,...}
                try:
                    import json

                    cfg = json.loads(data[7:])
                    detector.set_config(**cfg)
                    await websocket.send_json({"type": "config_ack", "ok": True})
                except Exception as e:
                    await websocket.send_json({"type": "error", "msg": str(e)})
                continue

            if data.startswith("data:image"):
                # data:image/jpeg;base64,...
                header, b64 = data.split(",", 1)
            else:
                b64 = data

            try:
                raw = base64.b64decode(b64)
                arr = np.frombuffer(raw, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                # Resize if huge (keep aspect)
                h, w = frame.shape[:2]
                if max(h, w) > 960:
                    scale = 960 / max(h, w)
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

                result = detector.process(frame)
                _record_alerts(result, source="webcam")

                # Encode annotated frame back
                ok, buf = cv2.imencode(
                    ".jpg", result.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75]
                )
                if not ok:
                    continue
                b64_out = base64.b64encode(buf).decode("ascii")

                payload = {
                    "type": "frame",
                    "image": f"data:image/jpeg;base64,{b64_out}",
                    "fps": round(result.fps, 1),
                    "alerts": result.alerts,
                    "detections": [
                        {
                            "label": d.label,
                            "confidence": round(d.confidence, 3),
                            "threat_level": d.threat_level,
                            "track_id": d.track_id,
                        }
                        for d in result.detections
                    ],
                    "timestamp": result.timestamp,
                }
                await websocket.send_json(payload)
            except Exception as e:
                logger.exception("Frame processing error: %s", e)
                await websocket.send_json({"type": "error", "msg": str(e)})
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.exception("WebSocket error: %s", e)
    finally:
        if websocket in ws_clients:
            ws_clients.remove(websocket)


# ---------------------------------------------------------------------------
# Video file upload + processing
# ---------------------------------------------------------------------------
@app.post("/api/upload")
async def upload_video(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.45),
):
    if not file.filename:
        raise HTTPException(400, "No filename")
    ext = Path(file.filename).suffix.lower()
    if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(400, f"Unsupported format: {ext}")

    job_id = uuid.uuid4().hex[:10]
    dest = UPLOAD_DIR / f"{job_id}{ext}"
    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)
    logger.info("Uploaded %s → %s (%.1f MB)", file.filename, dest, len(content) / 1e6)

    detector.set_config(conf_threshold=conf_threshold)

    # Process asynchronously and return a stream of annotated frames (MJPEG)
    async def generate():
        cap = cv2.VideoCapture(str(dest))
        if not cap.isOpened():
            yield b""
            return
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # Limit resolution for speed
                h, w = frame.shape[:2]
                if max(h, w) > 720:
                    scale = 720 / max(h, w)
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

                result = detector.process(frame)
                _record_alerts(result, source="upload")

                ok, buf = cv2.imencode(
                    ".jpg", result.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70]
                )
                if not ok:
                    continue
                frame_bytes = buf.tobytes()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
                await asyncio.sleep(0.01)  # yield control
        finally:
            cap.release()
            # Optional: keep file for a while or delete
            # dest.unlink(missing_ok=True)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ---------------------------------------------------------------------------
# Demo / Test mode
# ---------------------------------------------------------------------------
@app.get("/api/demo")
async def demo_stream():
    """Serve a continuous annotated stream from synthetic or demo assets."""
    demo_img_path = DEMO_DIR / "synthetic_test.jpg"
    if not demo_img_path.exists():
        _ensure_demo_assets()

    async def generate():
        # Loop a few synthetic frames with slight noise so detectors stay alive
        base = cv2.imread(str(demo_img_path))
        if base is None:
            base = np.zeros((480, 640, 3), dtype=np.uint8)
        frame_idx = 0
        while True:
            frame = base.copy()
            # Add slight random noise / moving rectangle to simulate motion
            noise = np.random.randint(0, 15, frame.shape, dtype=np.uint8)
            frame = cv2.add(frame, noise)
            # Moving "person" rectangle
            x = 150 + int(40 * np.sin(frame_idx * 0.1))
            cv2.rectangle(frame, (x, 120), (x + 120, 400), (0, 180, 0), -1)

            result = detector.process(frame)
            _record_alerts(result, source="demo")

            ok, buf = cv2.imencode(
                ".jpg", result.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70]
            )
            if ok:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                )
            frame_idx += 1
            await asyncio.sleep(0.08)  # ~12 FPS

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/test")
async def run_self_test():
    """One-shot self-test that exercises every detector path."""
    bundle = get_bundle()
    img_path = DEMO_DIR / "synthetic_test.jpg"
    if not img_path.exists():
        _ensure_demo_assets()
    frame = cv2.imread(str(img_path))
    if frame is None:
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    # Force all detectors on
    detector.set_config(
        enable_person=True,
        enable_fire=True,
        enable_weapon=True,
        enable_fall=True,
        enable_bag=True,
        conf_threshold=0.3,
    )
    result = detector.process(frame)
    snap = _save_snapshot(result.annotated_frame, "selftest")

    return {
        "ok": True,
        "models_ready": bundle.ready,
        "has_fire_model": bundle.has_fire_model,
        "has_weapon_model": bundle.has_weapon_model,
        "detections_found": len(result.detections),
        "alerts": result.alerts,
        "fps": result.fps,
        "snapshot": snap,
        "message": "Self-test completed successfully",
    }


# ---------------------------------------------------------------------------
# Single image inference (useful for debugging)
# ---------------------------------------------------------------------------
@app.post("/api/detect_image")
async def detect_image(file: UploadFile = File(...)):
    content = await file.read()
    arr = np.frombuffer(content, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Could not decode image")
    result = detector.process(frame)
    _record_alerts(result, source="image")
    ok, buf = cv2.imencode(".jpg", result.annotated_frame)
    b64 = base64.b64encode(buf).decode("ascii") if ok else ""
    return {
        "image": f"data:image/jpeg;base64,{b64}",
        "detections": [
            {
                "label": d.label,
                "confidence": round(d.confidence, 3),
                "bbox": d.bbox,
                "threat_level": d.threat_level,
                "track_id": d.track_id,
            }
            for d in result.detections
        ],
        "alerts": result.alerts,
        "fps": result.fps,
    }
