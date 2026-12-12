"""Convolutional Autoencoder for unusual construction-site scene anomaly detection."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger("siteshield.anomaly")


class SceneConvAutoencoder(nn.Module):
    """Convolutional Autoencoder operating on 128x128 RGB construction scene images."""

    def __init__(self, latent_channels: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, latent_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(latent_channels),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


@dataclass
class AnomalyResult:
    available: bool
    anomaly_score: Optional[float]
    threshold: float
    is_anomalous: bool
    heatmap_image: Optional[np.ndarray]
    message: str


class AnomalyDetectorService:
    """Inference wrapper for SceneConvAutoencoder with validation-calibrated threshold."""

    def __init__(self, model_path: str, meta_path: str, input_size: int = 128):
        self.model_path = Path(model_path)
        self.meta_path = Path(meta_path)
        self.input_size = input_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[SceneConvAutoencoder] = None
        self.threshold: float = 0.025
        self.pixel_error_scale: float = 0.08
        self.model_version: str = "untrained"
        self._load()

    def _load(self) -> None:
        if self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.threshold = float(meta.get("threshold", self.threshold))
                self.pixel_error_scale = float(meta.get("pixel_error_scale", self.pixel_error_scale))
                self.model_version = str(meta.get("model_version", "ae-v1"))
                self.input_size = int(meta.get("input_size", self.input_size))
            except Exception as exc:
                logger.warning("Failed reading autoencoder metadata: %s", exc)

        if not self.model_path.exists():
            logger.warning("Autoencoder checkpoint not found at %s; anomaly scoring disabled.", self.model_path)
            return

        try:
            model = SceneConvAutoencoder()
            state = torch.load(self.model_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self.model = model
            logger.info("Loaded Autoencoder from %s (threshold=%.5f)", self.model_path, self.threshold)
        except Exception as exc:
            logger.error("Failed loading autoencoder checkpoint: %s", exc)
            self.model = None

    def reload(self) -> None:
        self._load()

    def _preprocess(self, bgr_image: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        return tensor.to(self.device)

    def analyze(self, bgr_image: np.ndarray, threshold_override: Optional[float] = None) -> AnomalyResult:
        if self.model is None or bgr_image is None or bgr_image.size == 0:
            return AnomalyResult(
                available=False,
                anomaly_score=None,
                threshold=threshold_override or self.threshold,
                is_anomalous=False,
                heatmap_image=None,
                message="Autoencoder weights not loaded; anomaly inspection skipped.",
            )

        active_threshold = threshold_override if threshold_override is not None else self.threshold
        x = self._preprocess(bgr_image)
        with torch.no_grad():
            recon = self.model(x)
            sq_err = (x - recon) ** 2
            score = float(sq_err.mean().item())
            err_map = sq_err.mean(dim=1).squeeze(0).cpu().numpy()  # (H, W)

        h, w = bgr_image.shape[:2]
        err_resized = cv2.resize(err_map, (w, h), interpolation=cv2.INTER_CUBIC)
        err_blurred = cv2.GaussianBlur(err_resized, (15, 15), 0)

        scale = max(self.pixel_error_scale, active_threshold * 2.5, 1e-4)
        norm_map = np.clip(err_blurred / scale, 0.0, 1.0)
        uint8_map = (norm_map * 255).astype(np.uint8)
        color_heatmap = cv2.applyColorMap(uint8_map, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(bgr_image, 0.60, color_heatmap, 0.40, 0)

        is_anomalous = score > active_threshold
        msg = (
            f"Scene anomaly score {score:.5f} exceeds validation threshold {active_threshold:.5f} — review unusual region."
            if is_anomalous
            else f"Scene visual pattern within normal range (score {score:.5f} <= {active_threshold:.5f})."
        )

        return AnomalyResult(
            available=True,
            anomaly_score=round(score, 6),
            threshold=round(active_threshold, 6),
            is_anomalous=is_anomalous,
            heatmap_image=overlay,
            message=msg,
        )
