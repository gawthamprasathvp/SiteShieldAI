"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    app_name: str = "SiteShield AI"
    environment: str = "development"
    debug: bool = False

    secret_key: str = "siteshield-dev-secret-key-change-in-production-2026"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 720

    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'siteshield.db').as_posix()}"

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    max_image_size_mb: int = 20
    max_video_size_mb: int = 250
    upload_dir: str = str(PROJECT_ROOT / "backend" / "uploads")
    output_dir: str = str(PROJECT_ROOT / "backend" / "outputs")

    cnn_model_path: str = str(PROJECT_ROOT / "ml" / "checkpoints" / "cnn_best.pt")
    cnn_fallback_model: str = "yolo26n.pt"
    autoencoder_model_path: str = str(PROJECT_ROOT / "ml" / "checkpoints" / "autoencoder_best.pt")
    autoencoder_meta_path: str = str(PROJECT_ROOT / "ml" / "checkpoints" / "autoencoder_meta.json")
    lstm_model_path: str = str(PROJECT_ROOT / "ml" / "checkpoints" / "lstm_best.pt")
    lstm_meta_path: str = str(PROJECT_ROOT / "ml" / "checkpoints" / "lstm_meta.json")

    default_confidence_threshold: float = 0.35
    default_frame_sample_rate: int = 3
    default_persistence_seconds: float = 2.0

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.output_dir).mkdir(parents=True, exist_ok=True)
    return settings
