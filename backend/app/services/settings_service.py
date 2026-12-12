"""System settings persistence and typed accessors."""

import json
from typing import Any, Dict

from sqlalchemy.orm import Session

from app.models.db_models import SystemSetting
from app.schemas.schemas import SettingsUpdateRequest


def load_settings_dict(db: Session) -> Dict[str, Any]:
    rows = db.query(SystemSetting).all()
    raw = {r.setting_key: r.setting_value for r in rows}

    def _json_or(key: str, default: Any) -> Any:
        val = raw.get(key)
        if not val:
            return default
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return default

    return {
        "site_name": raw.get("site_name", "Northbridge Industrial Sector B"),
        "camera_name": raw.get("camera_name", "Gate-01 Overhead CCTV"),
        "camera_fps_target": int(float(raw.get("camera_fps_target", "15"))),
        "confidence_threshold": float(raw.get("confidence_threshold", "0.35")),
        "violation_persistence_seconds": float(raw.get("violation_persistence_seconds", "2.0")),
        "frame_sampling_rate": int(float(raw.get("frame_sampling_rate", "3"))),
        "anomaly_threshold": float(raw.get("anomaly_threshold", "0.025")),
        "required_ppe": _json_or(
            "required_ppe",
            {"helmet": True, "vest": True, "gloves": False, "boots": False, "goggles": False},
        ),
        "severity_mapping": _json_or(
            "severity_mapping",
            {
                "no_helmet": "high",
                "no_vest": "high",
                "no_gloves": "medium",
                "no_boots": "medium",
                "no_goggles": "medium",
                "forklift_proximity_violation": "critical",
                "uncertain_ppe": "review_required",
                "scene_anomaly": "review_required",
            },
        ),
        "restricted_zone_enabled": raw.get("restricted_zone_enabled", "false").lower() == "true",
    }


def update_settings_dict(db: Session, payload: SettingsUpdateRequest) -> Dict[str, Any]:
    updates: Dict[str, str] = {}
    data = payload.model_dump(exclude_none=True)

    for key, val in data.items():
        if isinstance(val, (dict, list)):
            updates[key] = json.dumps(val)
        elif isinstance(val, bool):
            updates[key] = "true" if val else "false"
        else:
            updates[key] = str(val)

    for key, val_str in updates.items():
        row = db.query(SystemSetting).filter(SystemSetting.setting_key == key).first()
        if row:
            row.setting_value = val_str
        else:
            db.add(SystemSetting(setting_key=key, setting_value=val_str))

    db.commit()
    return load_settings_dict(db)
