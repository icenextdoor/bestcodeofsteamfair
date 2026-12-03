"""
Model Manager – automatically downloads and caches YOLOv8 weights.
Falls back gracefully if any external URL is unavailable.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Optional

import httpx
from ultralytics import YOLO

logger = logging.getLogger("model_manager")

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Official ultralytics release assets
YOLOV8N_URL = "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt"

# Fire & Smoke (robust HF model)
FIRE_SMOKE_REPO = "rabahdev/fire-smoke-yolov8n"
FIRE_SMOKE_FILENAME = "best.pt"

# Threat / weapon model (gun, knife, etc.)
THREAT_REPO = "Subh775/Threat-Detection-YOLOv8n"
THREAT_FILENAME = "best.pt"  # will try common names

# Local fallbacks
LOCAL_YOLO = MODELS_DIR / "yolov8n.pt"
LOCAL_FIRE = MODELS_DIR / "fire_smoke.pt"
LOCAL_WEAPON = MODELS_DIR / "weapon.pt"


def _download_file(url: str, dest: Path, timeout: float = 120.0) -> bool:
    """Download a file with streaming and progress logging."""
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            downloaded = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(chunk_size=8192):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded * 100 // total
                        if pct % 20 == 0:
                            logger.info("Downloading %s … %d%%", dest.name, pct)
        logger.info("Downloaded %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
        return True
    except Exception as exc:
        logger.warning("Failed to download %s → %s: %s", url, dest, exc)
        if dest.exists():
            dest.unlink(missing_ok=True)
        return False


def _hf_download(repo_id: str, filename: str, dest: Path) -> bool:
    """Download a single file from Hugging Face Hub."""
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(MODELS_DIR),
            local_dir_use_symlinks=False,
        )
        # Move / copy to the expected destination name
        src = Path(path)
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        logger.info("HF download OK: %s → %s", filename, dest)
        return True
    except Exception as exc:
        logger.warning("HF download failed for %s/%s: %s", repo_id, filename, exc)
        return False


def ensure_yolov8n() -> Path:
    """Ensure standard YOLOv8n weights are present."""
    if LOCAL_YOLO.exists() and LOCAL_YOLO.stat().st_size > 1_000_000:
        return LOCAL_YOLO

    logger.info("Downloading official yolov8n.pt …")
    if _download_file(YOLOV8N_URL, LOCAL_YOLO):
        return LOCAL_YOLO

    # Ultralytics will auto-download on first YOLO() call if we let it
    logger.info("Falling back to Ultralytics auto-download for yolov8n.pt")
    try:
        model = YOLO("yolov8n.pt")  # triggers download into CWD or cache
        # Try to locate the downloaded file
        for candidate in [
            Path("yolov8n.pt"),
            Path.home() / ".cache" / "ultralytics" / "yolov8n.pt",
            MODELS_DIR / "yolov8n.pt",
        ]:
            if candidate.exists():
                shutil.copy2(candidate, LOCAL_YOLO)
                return LOCAL_YOLO
    except Exception as e:
        logger.error("Could not obtain yolov8n.pt: %s", e)

    raise RuntimeError("Unable to obtain yolov8n.pt – check network access")


def ensure_fire_smoke() -> Optional[Path]:
    """Download a dedicated fire/smoke YOLOv8 model. Returns None on failure."""
    if LOCAL_FIRE.exists() and LOCAL_FIRE.stat().st_size > 1_000_000:
        return LOCAL_FIRE

    logger.info("Attempting to download fire/smoke model from Hugging Face …")
    # Try a few common filenames
    for fname in ("best.pt", "fire_smoke_yolov8n.pt", "last.pt", "model.pt"):
        if _hf_download(FIRE_SMOKE_REPO, fname, LOCAL_FIRE):
            return LOCAL_FIRE

    # Alternative repo
    alt_repos = [
        ("aryantyagiase/yolov8-fire-smoke-detection", "best.pt"),
        ("mfranzon/fire-smoke-yolov8", "fire_smoke_yolov8.pt"),
    ]
    for repo, fname in alt_repos:
        if _hf_download(repo, fname, LOCAL_FIRE):
            return LOCAL_FIRE

    logger.warning("No dedicated fire/smoke weights found – will use HSV + general YOLO fallback")
    return None


def ensure_weapon() -> Optional[Path]:
    """Download a threat/weapon detection model if available."""
    if LOCAL_WEAPON.exists() and LOCAL_WEAPON.stat().st_size > 1_000_000:
        return LOCAL_WEAPON

    logger.info("Attempting to download weapon/threat model …")
    for fname in ("best.pt", "Threat-Detection-YOLOv8n.pt", "yolov8n.pt", "model.pt"):
        if _hf_download(THREAT_REPO, fname, LOCAL_WEAPON):
            return LOCAL_WEAPON

    logger.warning("No dedicated weapon weights found – will use general YOLO class heuristics")
    return None


class ModelBundle:
    """Holds loaded YOLO models and availability flags."""

    def __init__(self):
        self.person_model: Optional[YOLO] = None
        self.fire_model: Optional[YOLO] = None
        self.weapon_model: Optional[YOLO] = None
        self.has_fire_model = False
        self.has_weapon_model = False
        self.ready = False

    def load(self) -> None:
        logger.info("Loading models …")
        # Always load the general person / object model
        yolo_path = ensure_yolov8n()
        self.person_model = YOLO(str(yolo_path))
        logger.info("Person / general detector ready")

        fire_path = ensure_fire_smoke()
        if fire_path:
            try:
                self.fire_model = YOLO(str(fire_path))
                self.has_fire_model = True
                logger.info("Fire/Smoke detector ready")
            except Exception as e:
                logger.warning("Could not load fire model: %s", e)

        weapon_path = ensure_weapon()
        if weapon_path:
            try:
                self.weapon_model = YOLO(str(weapon_path))
                self.has_weapon_model = True
                logger.info("Weapon detector ready")
            except Exception as e:
                logger.warning("Could not load weapon model: %s", e)

        self.ready = True
        logger.info(
            "Model bundle ready | fire=%s weapon=%s",
            self.has_fire_model,
            self.has_weapon_model,
        )


# Singleton used by the rest of the application
bundle = ModelBundle()


def get_bundle() -> ModelBundle:
    if not bundle.ready:
        bundle.load()
    return bundle
