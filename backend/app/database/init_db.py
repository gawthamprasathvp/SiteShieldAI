"""Database initialization, default system settings, and schema migration helpers."""

import json
import logging
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.orm import Session

from app.core.security import hash_password
from app.database.session import Base, SessionLocal, engine
from app.models.db_models import SystemSetting, User

logger = logging.getLogger("siteshield.db")

DEFAULT_SETTINGS = {
    "site_name": "Northbridge Industrial Sector B",
    "camera_name": "Gate-01 Overhead CCTV",
    "camera_fps_target": "15",
    "confidence_threshold": "0.35",
    "violation_persistence_seconds": "2.0",
    "frame_sampling_rate": "3",
    "anomaly_threshold": "0.01001",
    "required_ppe": json.dumps({
        "helmet": True,
        "vest": True,
        "gloves": False,
        "boots": False,
        "goggles": False,
    }),
    "severity_mapping": json.dumps({
        "no_helmet": "high",
        "no_vest": "high",
        "no_gloves": "medium",
        "no_boots": "medium",
        "no_goggles": "medium",
        "forklift_proximity_violation": "critical",
        "uncertain_ppe": "review_required",
        "scene_anomaly": "review_required",
    }),
    "restricted_zone_enabled": "false",
}


def init_db() -> None:
    """Create tables if missing and seed initial settings and default admin user."""
    Base.metadata.create_all(bind=engine)
    inspector = sa_inspect(engine)
    logger.info("Initialized database tables: %s", inspector.get_table_names())

    db: Session = SessionLocal()
    try:
        for key, value in DEFAULT_SETTINGS.items():
            existing = db.query(SystemSetting).filter(SystemSetting.setting_key == key).first()
            if not existing:
                db.add(SystemSetting(setting_key=key, setting_value=value))

        # Seed an initial admin account if user table is empty so the platform is usable out of the box
        if db.query(User).count() == 0:
            admin = User(
                username="admin",
                email="admin@siteshield.ai",
                password_hash=hash_password("SiteShield@2026"),
                role="admin",
            )
            inspector_user = User(
                username="inspector",
                email="inspector@siteshield.ai",
                password_hash=hash_password("Inspector@2026"),
                role="safety_officer",
            )
            db.add_all([admin, inspector_user])
            logger.info("Seeded default admin and safety_officer accounts.")

        db.commit()
    finally:
        db.close()
