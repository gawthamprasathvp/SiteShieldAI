"""FastAPI application entrypoint for SiteShield AI."""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Ensure backend/ is on sys.path whether launched from repo root or backend/
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api import auth, dashboard, incidents, inspection, model, settings as settings_api
from app.core.config import get_settings
from app.core.logging_config import setup_logging
from app.database.init_db import init_db
from app.services.ml_registry import get_ml_registry

cfg = get_settings()
logger = setup_logging(debug=cfg.debug)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting SiteShield AI backend...")
    init_db()
    # Warm up model registry gracefully (non-fatal if checkpoints are absent)
    get_ml_registry()
    yield
    logger.info("Shutting down SiteShield AI backend.")


app = FastAPI(
    title="SiteShield AI API",
    description="AI-Powered Construction Site Safety Violation Detection and Monitoring Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount outputs directory for evidence images & processed media
Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=cfg.output_dir), name="outputs")

app.include_router(auth.router)
app.include_router(dashboard.router)
app.include_router(inspection.router)
app.include_router(incidents.router)
app.include_router(model.router)
app.include_router(settings_api.router)


@app.get("/api/health")
def health_check():
    registry = get_ml_registry()
    return {
        "status": "ok",
        "app": cfg.app_name,
        "detector_loaded": registry.detector.model is not None,
        "detector_version": registry.detector.model_version,
        "autoencoder_loaded": registry.anomaly.model is not None,
        "lstm_loaded": registry.lstm.model is not None,
    }
