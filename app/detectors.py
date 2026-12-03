"""
Multi-threat detection pipeline.
Supports simultaneous or selective running of:
  - Person / Intrusion (with tracking IDs)
  - Fire & Smoke
  - Weapon (gun / knife)
  - Fall / anomaly / unattended bag heuristics
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from .model_manager import get_bundle

logger = logging.getLogger("detectors")

# COCO class indices we care about
COCO_PERSON = 0
COCO_BAG_CLASSES = {24, 26, 28}  # backpack, handbag, suitcase
COCO_WEAPON_HEURISTIC = set()  # no direct weapon classes; use dedicated model

# Colors (BGR)
COLOR_PERSON = (0, 255, 0)
COLOR_FIRE = (0, 0, 255)
COLOR_SMOKE = (128, 128, 128)
COLOR_WEAPON = (0, 165, 255)
COLOR_FALL = (255, 0, 255)
COLOR_BAG = (255, 255, 0)
COLOR_ALERT = (0, 0, 255)


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1,y1,x2,y2
    track_id: Optional[int] = None
    threat_level: str = "info"  # info | warning | critical
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameResult:
    annotated_frame: np.ndarray
    detections: List[Detection]
    fps: float
    timestamp: float
    alerts: List[str]


class Tracker:
    """Simple centroid tracker for person IDs."""

    def __init__(self, max_disappeared: int = 30, max_distance: float = 80.0):
        self.next_id = 1
        self.objects: Dict[int, Tuple[float, float]] = {}
        self.disappeared: Dict[int, int] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=30))

    def update(self, rects: List[Tuple[int, int, int, int]]) -> Dict[int, Tuple[int, int, int, int]]:
        if len(rects) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self._deregister(oid)
            return {}

        input_centroids = np.array(
            [[(r[0] + r[2]) / 2, (r[1] + r[3]) / 2] for r in rects], dtype="float"
        )

        if len(self.objects) == 0:
            for i, c in enumerate(input_centroids):
                self._register(c)
            return {i + 1: rects[i] for i in range(len(rects))}

        object_ids = list(self.objects.keys())
        object_centroids = np.array(list(self.objects.values()))

        # Pairwise distances
        D = np.linalg.norm(object_centroids[:, None] - input_centroids[None, :], axis=2)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        assignments: Dict[int, int] = {}

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self.max_distance:
                continue
            oid = object_ids[row]
            self.objects[oid] = tuple(input_centroids[col])
            self.disappeared[oid] = 0
            self.history[oid].append(self.objects[oid])
            assignments[oid] = col
            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(D.shape[0])) - used_rows
        unused_cols = set(range(D.shape[1])) - used_cols

        for row in unused_rows:
            oid = object_ids[row]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                self._deregister(oid)

        for col in unused_cols:
            self._register(tuple(input_centroids[col]))

        # Build final mapping oid -> bbox
        result = {}
        # Re-match after possible new registrations
        for oid, centroid in self.objects.items():
            # find closest remaining rect
            best_idx, best_dist = None, float("inf")
            for i, r in enumerate(rects):
                cx = (r[0] + r[2]) / 2
                cy = (r[1] + r[3]) / 2
                dist = np.hypot(cx - centroid[0], cy - centroid[1])
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i
            if best_idx is not None and best_dist < self.max_distance * 1.5:
                result[oid] = rects[best_idx]
        return result

    def _register(self, centroid):
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.history[self.next_id].append(centroid)
        self.next_id += 1

    def _deregister(self, oid):
        del self.objects[oid]
        del self.disappeared[oid]
        if oid in self.history:
            del self.history[oid]

    def is_falling(self, oid: int, bbox: Tuple[int, int, int, int]) -> bool:
        """Heuristic: sudden increase in aspect ratio (width/height) + downward motion."""
        hist = self.history.get(oid)
        if not hist or len(hist) < 5:
            return False
        x1, y1, x2, y2 = bbox
        w, h = max(1, x2 - x1), max(1, y2 - y1)
        aspect = w / h
        # Standing person aspect ~0.4-0.6; falling/lying > 1.2
        if aspect < 1.1:
            return False
        # Check vertical velocity of centroid
        cy_now = (y1 + y2) / 2
        cy_prev = hist[-5][1]
        if cy_now - cy_prev > 25:  # moved downward significantly
            return True
        return aspect > 1.4


class MultiThreatDetector:
    def __init__(
        self,
        conf_threshold: float = 0.45,
        enable_person: bool = True,
        enable_fire: bool = True,
        enable_weapon: bool = True,
        enable_fall: bool = True,
        enable_bag: bool = True,
    ):
        self.conf = conf_threshold
        self.enable_person = enable_person
        self.enable_fire = enable_fire
        self.enable_weapon = enable_weapon
        self.enable_fall = enable_fall
        self.enable_bag = enable_bag

        self.tracker = Tracker()
        self.bag_timers: Dict[str, float] = {}  # key -> first_seen
        self.last_fps_time = time.time()
        self.frame_count = 0
        self.current_fps = 0.0

        # HSV fire ranges (fallback)
        self.fire_lower1 = np.array([0, 120, 180], dtype=np.uint8)
        self.fire_upper1 = np.array([25, 255, 255], dtype=np.uint8)
        self.fire_lower2 = np.array([160, 100, 180], dtype=np.uint8)
        self.fire_upper2 = np.array([180, 255, 255], dtype=np.uint8)

        self.bundle = get_bundle()

    def set_config(self, **kwargs):
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
            elif k == "conf_threshold":
                self.conf = float(v)

    def process(self, frame: np.ndarray) -> FrameResult:
        start = time.time()
        h, w = frame.shape[:2]
        annotated = frame.copy()
        detections: List[Detection] = []
        alerts: List[str] = []

        # ---------- Person detection + tracking ----------
        person_rects: List[Tuple[int, int, int, int]] = []
        if self.enable_person and self.bundle.person_model is not None:
            results = self.bundle.person_model.predict(
                frame, conf=self.conf, classes=[COCO_PERSON], verbose=False, imgsz=640
            )
            if results and len(results[0].boxes):
                boxes = results[0].boxes
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    person_rects.append((x1, y1, x2, y2))
                    detections.append(
                        Detection(
                            label="person",
                            confidence=conf,
                            bbox=(x1, y1, x2, y2),
                            threat_level="info",
                        )
                    )

        # Update tracker
        tracked = self.tracker.update(person_rects)

        # Draw tracked persons + fall check
        for tid, (x1, y1, x2, y2) in tracked.items():
            color = COLOR_PERSON
            label = f"ID:{tid}"
            is_fall = False
            if self.enable_fall:
                is_fall = self.tracker.is_falling(tid, (x1, y1, x2, y2))
                if is_fall:
                    color = COLOR_FALL
                    label = f"FALL ID:{tid}"
                    alerts.append(f"FALL detected – track {tid}")
                    detections.append(
                        Detection(
                            label="fall",
                            confidence=0.85,
                            bbox=(x1, y1, x2, y2),
                            track_id=tid,
                            threat_level="critical",
                        )
                    )
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        # ---------- Fire / Smoke ----------
        if self.enable_fire:
            fire_dets = self._detect_fire_smoke(frame)
            for d in fire_dets:
                detections.append(d)
                x1, y1, x2, y2 = d.bbox
                color = COLOR_FIRE if d.label == "fire" else COLOR_SMOKE
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    f"{d.label} {d.confidence:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
                if d.threat_level == "critical":
                    alerts.append(f"{d.label.upper()} detected ({d.confidence:.0%})")

        # ---------- Weapon ----------
        if self.enable_weapon:
            weapon_dets = self._detect_weapons(frame)
            for d in weapon_dets:
                detections.append(d)
                x1, y1, x2, y2 = d.bbox
                cv2.rectangle(annotated, (x1, y1), (x2, y2), COLOR_WEAPON, 3)
                cv2.putText(
                    annotated,
                    f"{d.label} {d.confidence:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    COLOR_WEAPON,
                    2,
                )
                alerts.append(f"WEAPON: {d.label} ({d.confidence:.0%})")

        # ---------- Unattended bag heuristic ----------
        if self.enable_bag and self.bundle.person_model is not None:
            bag_dets = self._detect_unattended_bags(frame, tracked)
            for d in bag_dets:
                detections.append(d)
                x1, y1, x2, y2 = d.bbox
                cv2.rectangle(annotated, (x1, y1), (x2, y2), COLOR_BAG, 2)
                cv2.putText(
                    annotated,
                    f"UNATTENDED {d.label}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    COLOR_BAG,
                    2,
                )
                alerts.append(f"Unattended bag / luggage")

        # FPS
        self.frame_count += 1
        now = time.time()
        if now - self.last_fps_time >= 1.0:
            self.current_fps = self.frame_count / (now - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = now

        # Overlay status bar
        status = " | ".join(
            [
                f"FPS:{self.current_fps:.1f}",
                f"Persons:{len(tracked)}",
                f"Threats:{len([d for d in detections if d.threat_level != 'info'])}",
            ]
        )
        cv2.rectangle(annotated, (0, 0), (w, 28), (0, 0, 0), -1)
        cv2.putText(
            annotated,
            status,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
        )

        if alerts:
            # Red alert banner
            cv2.rectangle(annotated, (0, h - 36), (w, h), (0, 0, 180), -1)
            cv2.putText(
                annotated,
                "⚠ ALERT: " + " • ".join(alerts[:3]),
                (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

        elapsed = time.time() - start
        return FrameResult(
            annotated_frame=annotated,
            detections=detections,
            fps=self.current_fps,
            timestamp=time.time(),
            alerts=alerts,
        )

    def _detect_fire_smoke(self, frame: np.ndarray) -> List[Detection]:
        dets: List[Detection] = []
        # Prefer dedicated model
        if self.bundle.has_fire_model and self.bundle.fire_model is not None:
            results = self.bundle.fire_model.predict(
                frame, conf=max(0.25, self.conf - 0.1), verbose=False, imgsz=640
            )
            if results and len(results[0].boxes):
                names = results[0].names
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    label = names.get(cls_id, f"class_{cls_id}").lower()
                    if "fire" in label or "flame" in label:
                        dets.append(
                            Detection(
                                label="fire",
                                confidence=conf,
                                bbox=(x1, y1, x2, y2),
                                threat_level="critical",
                            )
                        )
                    elif "smoke" in label:
                        dets.append(
                            Detection(
                                label="smoke",
                                confidence=conf,
                                bbox=(x1, y1, x2, y2),
                                threat_level="warning",
                            )
                        )
            return dets

        # HSV + motion fallback for fire
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, self.fire_lower1, self.fire_upper1)
        mask2 = cv2.inRange(hsv, self.fire_lower2, self.fire_upper2)
        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = frame.shape[:2]
        min_area = (h * w) * 0.002  # ignore tiny blobs
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            # Simple brightness check inside region
            roi = frame[y : y + bh, x : x + bw]
            if roi.size == 0:
                continue
            mean_val = np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
            if mean_val > 140:
                conf = min(0.95, 0.4 + area / (h * w) * 5)
                dets.append(
                    Detection(
                        label="fire",
                        confidence=float(conf),
                        bbox=(x, y, x + bw, y + bh),
                        threat_level="critical",
                    )
                )
        return dets

    def _detect_weapons(self, frame: np.ndarray) -> List[Detection]:
        dets: List[Detection] = []
        if self.bundle.has_weapon_model and self.bundle.weapon_model is not None:
            results = self.bundle.weapon_model.predict(
                frame, conf=max(0.3, self.conf - 0.05), verbose=False, imgsz=640
            )
            if results and len(results[0].boxes):
                names = results[0].names
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    label = names.get(cls_id, f"class_{cls_id}").lower()
                    # Normalize labels
                    if any(k in label for k in ("gun", "pistol", "rifle", "firearm", "weapon")):
                        label = "gun"
                    elif "knife" in label or "blade" in label:
                        label = "knife"
                    elif "grenade" in label or "explosive" in label:
                        label = "explosive"
                    dets.append(
                        Detection(
                            label=label,
                            confidence=conf,
                            bbox=(x1, y1, x2, y2),
                            threat_level="critical",
                        )
                    )
        return dets

    def _detect_unattended_bags(
        self, frame: np.ndarray, tracked_persons: Dict[int, Tuple[int, int, int, int]]
    ) -> List[Detection]:
        dets: List[Detection] = []
        results = self.bundle.person_model.predict(
            frame, conf=self.conf, classes=list(COCO_BAG_CLASSES), verbose=False, imgsz=640
        )
        if not results or not len(results[0].boxes):
            return dets

        person_centroids = []
        for bbox in tracked_persons.values():
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            person_centroids.append((cx, cy))

        now = time.time()
        names = results[0].names
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            label = names.get(cls_id, "bag")
            bag_cx = (x1 + x2) / 2
            bag_cy = (y1 + y2) / 2

            # Is any person nearby?
            nearby = False
            for pcx, pcy in person_centroids:
                if np.hypot(pcx - bag_cx, pcy - bag_cy) < 120:
                    nearby = True
                    break

            key = f"{x1//20}_{y1//20}_{x2//20}_{y2//20}"  # quantized key
            if not nearby:
                if key not in self.bag_timers:
                    self.bag_timers[key] = now
                elif now - self.bag_timers[key] > 8.0:  # unattended > 8 s
                    dets.append(
                        Detection(
                            label=label,
                            confidence=conf,
                            bbox=(x1, y1, x2, y2),
                            threat_level="warning",
                            extra={"unattended_seconds": now - self.bag_timers[key]},
                        )
                    )
            else:
                self.bag_timers.pop(key, None)

        # Cleanup old bag timers
        expired = [k for k, t in self.bag_timers.items() if now - t > 60]
        for k in expired:
            del self.bag_timers[k]

        return dets
