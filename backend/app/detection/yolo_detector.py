"""CNN Object Detection Engine powered by Ultralytics YOLO (YOLO26 / YOLO11)."""

import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app.detection.ppe_associator import RawDetection, WorkerAssessment, normalize_class_name

logger = logging.getLogger("siteshield.detector")


class YOLODetectorService:
    """Thread-safe Ultralytics YOLO detector and ByteTrack tracker wrapper."""

    def __init__(self, primary_weights: str, fallback_weights: str = "yolo26n.pt"):
        self.primary_weights = Path(primary_weights)
        self.fallback_weights = fallback_weights
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model: Optional[YOLO] = None
        self.model_version: str = "unloaded"
        self.is_fine_tuned: bool = False
        self._lock = threading.Lock()
        self._load_model()

    def _load_model(self) -> None:
        with self._lock:
            if self.primary_weights.exists():
                try:
                    self.model = YOLO(str(self.primary_weights))
                    self.model_version = f"fine-tuned:{self.primary_weights.name}"
                    self.is_fine_tuned = True
                    logger.info("Loaded fine-tuned CNN detector: %s on %s", self.primary_weights, self.device)
                    return
                except Exception as exc:
                    logger.error("Failed loading fine-tuned weights %s: %s", self.primary_weights, exc)

            # Graceful fallback to pretrained base model
            for candidate in [self.fallback_weights, "yolo11n.pt"]:
                try:
                    self.model = YOLO(candidate)
                    self.model_version = f"pretrained-baseline:{candidate}"
                    self.is_fine_tuned = False
                    logger.warning(
                        "Fine-tuned weights not found at %s; loaded pretrained baseline %s.",
                        self.primary_weights,
                        candidate,
                    )
                    return
                except Exception as exc:
                    logger.warning("Could not load fallback %s: %s", candidate, exc)

            self.model = None
            self.model_version = "unavailable"
            self.is_fine_tuned = False
            logger.error("No YOLO detector model could be loaded.")

    def reload(self) -> None:
        self._load_model()

    def predict(self, bgr_image: np.ndarray, conf: float = 0.25, imgsz: int = 640) -> List[RawDetection]:
        if self.model is None:
            raise RuntimeError("YOLO detector model is not loaded.")

        with self._lock:
            results = self.model.predict(
                source=bgr_image,
                conf=conf,
                imgsz=imgsz,
                device=self.device,
                verbose=False,
            )

        return self._parse_results(results[0], with_tracking=False)

    def create_tracker_instance(self) -> Optional[YOLO]:
        """
        Create an independent YOLO instance for per-video stateful ByteTrack tracking
        so concurrent or sequential videos do not collide in Ultralytics tracker state.
        """
        weights = str(self.primary_weights) if self.primary_weights.exists() else self.fallback_weights
        try:
            return YOLO(weights)
        except Exception as exc:
            logger.error("Failed creating dedicated tracker instance: %s", exc)
            return None

    def track_frame(
        self,
        tracker_model: YOLO,
        bgr_image: np.ndarray,
        conf: float = 0.25,
        imgsz: int = 640,
    ) -> List[RawDetection]:
        results = tracker_model.track(
            source=bgr_image,
            conf=conf,
            imgsz=imgsz,
            device=self.device,
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )
        return self._parse_results(results[0], with_tracking=True)

    @staticmethod
    def _parse_results(res, with_tracking: bool) -> List[RawDetection]:
        detections: List[RawDetection] = []
        if res is None or res.boxes is None or len(res.boxes) == 0:
            return detections

        names: Dict[int, str] = res.names or {}
        boxes = res.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = (
            boxes.id.cpu().numpy().astype(int)
            if (with_tracking and boxes.id is not None)
            else None
        )

        for i in range(len(xyxy)):
            raw_name = names.get(int(clss[i]), str(clss[i]))
            norm_name = normalize_class_name(raw_name)
            tid = int(ids[i]) if ids is not None else None
            detections.append(
                RawDetection(
                    class_name=norm_name,
                    confidence=float(confs[i]),
                    x1=float(xyxy[i][0]),
                    y1=float(xyxy[i][1]),
                    x2=float(xyxy[i][2]),
                    y2=float(xyxy[i][3]),
                    tracking_id=tid,
                )
            )
        return detections


def draw_safety_annotations(
    bgr_image: np.ndarray,
    detections: List[RawDetection],
    assessments: List[WorkerAssessment],
    anomaly_score: Optional[float] = None,
    anomaly_flag: bool = False,
) -> np.ndarray:
    """Render clean, industrial-style bounding boxes and worker compliance overlays."""
    canvas = bgr_image.copy()

    # Draw non-person detections (PPE items and forklifts) subtly
    for det in detections:
        if det.class_name == "person":
            continue
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        if det.class_name.startswith("no_"):
            color = (68, 68, 239)  # Red BGR
        elif det.class_name == "forklift":
            color = (246, 130, 59)  # Blue BGR
        else:
            color = (129, 185, 16)  # Emerald BGR

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.putText(
            canvas,
            label,
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    # Draw worker assessments prominently
    for w in assessments:
        x1, y1, x2, y2 = map(int, w.bbox)
        if w.compliance_status == "violation":
            box_color = (68, 68, 239)  # Red
            badge_text = f"ID #{w.tracking_id} VIOLATION"
        elif w.compliance_status == "review_required":
            box_color = (11, 158, 245)  # Amber
            badge_text = f"ID #{w.tracking_id} REVIEW"
        else:
            box_color = (129, 185, 16)  # Green
            badge_text = f"ID #{w.tracking_id} COMPLIANT"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)

        # Compact PPE summary tag
        h_st = w.ppe_status.get("helmet")
        v_st = w.ppe_status.get("vest")
        h_tag = "H:OK" if (h_st and h_st.status == "present") else ("H:NO" if (h_st and h_st.status == "missing") else "H:?")
        v_tag = "V:OK" if (v_st and v_st.status == "present") else ("V:NO" if (v_st and v_st.status == "missing") else "V:?")
        full_label = f"{badge_text} | {h_tag} {v_tag}"

        (tw, th), _ = cv2.getTextSize(full_label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 8, ty), box_color, -1)
        cv2.putText(
            canvas,
            full_label,
            (x1 + 4, ty - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if anomaly_score is not None:
        banner = f"Scene Anomaly Score: {anomaly_score:.4f} ({'ANOMALOUS' if anomaly_flag else 'Normal'})"
        bcolor = (11, 158, 245) if anomaly_flag else (148, 163, 184)
        cv2.rectangle(canvas, (8, 8), (430, 34), (15, 23, 42), -1)
        cv2.putText(canvas, banner, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bcolor, 1, cv2.LINE_AA)

    return canvas
