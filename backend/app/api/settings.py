"""System settings routes."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_current_user, require_roles
from app.database.session import get_db
from app.models.db_models import User
from app.schemas.schemas import SettingsUpdateRequest
from app.services.settings_service import load_settings_dict, update_settings_dict

router = APIRouter(prefix="/api/settings", tags=["Settings"])


@router.get("")
def get_settings_endpoint(
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    return load_settings_dict(db)


@router.patch("")
def update_settings_endpoint(
    payload: SettingsUpdateRequest,
    db: Session = Depends(get_db),
    _user: User = Depends(require_roles("admin", "safety_officer")),
):
    return update_settings_dict(db, payload)
