# AI Multi-Threat Real-Time Surveillance

Production-ready FastAPI + YOLOv8 web application for multi-threat video detection.  
Designed for zero-config deploy on **Railway**.

## Features

- **Fire & Smoke** detection (dedicated YOLOv8 weights + HSV fallback)
- **Weapon** detection (gun / knife / explosive when weights available)
- **Person / Intrusion** with tracking IDs
- **Fall / Anomaly** heuristic
- **Unattended bag / luggage** detection
- Live browser webcam (WebSocket, works over HTTPS)
- Video file upload
- Demo / synthetic test mode + one-click self-test
- Real-time annotated stream, FPS counter, red alert banner, browser siren
- Alert history with snapshots

## Quick Start (Local)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```

Open http://localhost:8080

## Railway Deploy

1. Push this repo to GitHub.
2. Create a new Railway project → Deploy from GitHub repo.
3. Railway will detect the `Dockerfile` and `railway.json`.
4. The app binds to `0.0.0.0:$PORT` automatically.
5. After deploy, open the public URL and click **Demo / Test Mode** or **Run Self-Test**.

No environment variables are required.

## Project Layout

```
├── app/
│   ├── main.py            # FastAPI routes + WebSocket
│   ├── detectors.py       # Multi-threat pipeline
│   └── model_manager.py   # Auto-download of YOLO weights
├── templates/index.html   # Dark command-center UI
├── models/                # Weights downloaded at runtime
├── uploads/ snapshots/ demo/
├── Dockerfile
├── Procfile
├── railway.json
└── requirements.txt
```

## Models

On first boot the app downloads:

- Official `yolov8n.pt` (person + general objects)
- Fire/Smoke fine-tuned weights from Hugging Face (`rabahdev/fire-smoke-yolov8n`)
- Optional threat/weapon weights (`Subh775/Threat-Detection-YOLOv8n`)

If a download fails, detectors fall back to HSV color + motion heuristics (fire) or general COCO classes so the service never crashes.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Web UI |
| GET | `/health` | Health check (Railway) |
| GET | `/api/status` | Runtime status + config |
| POST | `/api/config` | Update detector toggles / threshold |
| WS | `/ws/detect` | Live webcam frames (base64 JPEG) |
| POST | `/api/upload` | Video file → MJPEG annotated stream |
| GET | `/api/demo` | Continuous synthetic demo stream |
| POST | `/api/test` | One-shot self-test of all detectors |
| GET | `/api/history` | Recent alerts |
| DELETE | `/api/history` | Clear history |

## Notes for Railway

- Uses `opencv-python-headless` and CPU-only PyTorch to stay within memory limits.
- Single worker (`--workers 1`) because OpenCV / YOLO are not multi-process friendly.
- Models are cached in the container filesystem after first download.

## License

MIT – free for commercial and personal use.
