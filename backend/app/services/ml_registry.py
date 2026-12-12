"""Centralized ML model registry and training job tracker."""

import threading
from functools import lru_cache
from typing import Any, Dict

from app.anomaly.autoencoder import AnomalyDetectorService
from app.core.config import get_settings
from app.detection.yolo_detector import YOLODetectorService
from app.temporal.lstm_model import LSTMTemporalService


class MLRegistry:
    def __init__(self):
        cfg = get_settings()
        self.detector = YOLODetectorService(
            primary_weights=cfg.cnn_model_path,
            fallback_weights=cfg.cnn_fallback_model,
        )
        self.anomaly = AnomalyDetectorService(
            model_path=cfg.autoencoder_model_path,
            meta_path=cfg.autoencoder_meta_path,
        )
        self.lstm = LSTMTemporalService(
            model_path=cfg.lstm_model_path,
            meta_path=cfg.lstm_meta_path,
        )
        self._train_lock = threading.Lock()
        self.training_state: Dict[str, Any] = {
            "status": "idle",
            "progress": 0.0,
            "message": "No active training job.",
            "model_variant": None,
            "epochs": None,
            "started_at": None,
            "finished_at": None,
            "result": None,
        }

    def reload_all(self) -> None:
        self.detector.reload()
        self.anomaly.reload()
        self.lstm._load()


@lru_cache
def get_ml_registry() -> MLRegistry:
    return MLRegistry()
