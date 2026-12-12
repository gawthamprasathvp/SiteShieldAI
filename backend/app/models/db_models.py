"""SQLAlchemy ORM models for SiteShield AI."""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.database.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(32), nullable=False, default="safety_officer")
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class Inspection(Base):
    __tablename__ = "inspections"

    id = Column(Integer, primary_key=True, index=True)
    inspection_type = Column(String(16), nullable=False, index=True)  # image | video
    source_filename = Column(String(512), nullable=False)
    processed_filename = Column(String(512), nullable=True)
    status = Column(String(32), nullable=False, default="queued", index=True)
    progress = Column(Float, nullable=False, default=0.0)
    total_workers = Column(Integer, nullable=False, default=0)
    total_violations = Column(Integer, nullable=False, default=0)
    pending_reviews = Column(Integer, nullable=False, default=0)
    compliance_percentage = Column(Float, nullable=False, default=100.0)
    anomaly_score = Column(Float, nullable=True)
    anomaly_flag = Column(Boolean, nullable=False, default=False)
    anomaly_heatmap_path = Column(String(512), nullable=True)
    model_version = Column(String(128), nullable=True)
    processing_time_ms = Column(Float, nullable=True)
    error_message = Column(Text, nullable=True)
    summary_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    detections = relationship("Detection", back_populates="inspection", cascade="all, delete-orphan")
    workers = relationship("Worker", back_populates="inspection", cascade="all, delete-orphan")
    incidents = relationship("Incident", back_populates="inspection", cascade="all, delete-orphan")


class Detection(Base):
    __tablename__ = "detections"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), nullable=False, index=True)
    class_name = Column(String(64), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    x1 = Column(Float, nullable=False)
    y1 = Column(Float, nullable=False)
    x2 = Column(Float, nullable=False)
    y2 = Column(Float, nullable=False)
    frame_number = Column(Integer, nullable=False, default=0)
    timestamp = Column(Float, nullable=False, default=0.0)
    worker_tracking_id = Column(Integer, nullable=True)

    inspection = relationship("Inspection", back_populates="detections")

    __table_args__ = (
        Index("ix_detections_inspection_frame", "inspection_id", "frame_number"),
    )


class Worker(Base):
    __tablename__ = "workers"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), nullable=False, index=True)
    tracking_id = Column(Integer, nullable=False, index=True)
    first_seen = Column(Float, nullable=False, default=0.0)
    last_seen = Column(Float, nullable=False, default=0.0)
    helmet_status = Column(String(32), nullable=False, default="uncertain")
    vest_status = Column(String(32), nullable=False, default="uncertain")
    gloves_status = Column(String(32), nullable=False, default="uncertain")
    boots_status = Column(String(32), nullable=False, default="uncertain")
    goggles_status = Column(String(32), nullable=False, default="uncertain")
    visibility_status = Column(String(128), nullable=False, default="sufficient")
    compliance_status = Column(String(32), nullable=False, default="review_required")

    inspection = relationship("Inspection", back_populates="workers")
    incidents = relationship("Incident", back_populates="worker")

    __table_args__ = (
        Index("ix_workers_inspection_track", "inspection_id", "tracking_id"),
    )


class Incident(Base):
    __tablename__ = "incidents"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), nullable=False, index=True)
    worker_id = Column(Integer, ForeignKey("workers.id", ondelete="SET NULL"), nullable=True, index=True)
    worker_tracking_id = Column(Integer, nullable=True)
    violation_type = Column(String(64), nullable=False, index=True)
    severity = Column(String(32), nullable=False, index=True)  # critical | high | medium | review_required
    confidence = Column(Float, nullable=False, default=0.0)
    evidence_path = Column(String(512), nullable=True)
    frame_number = Column(Integer, nullable=False, default=0)
    timestamp = Column(Float, nullable=False, default=0.0)
    visibility_status = Column(String(128), nullable=False, default="sufficient")
    review_status = Column(String(32), nullable=False, default="pending_review", index=True)
    reviewer_comment = Column(Text, nullable=True)
    corrective_action = Column(Text, nullable=True)
    temporal_source = Column(String(32), nullable=False, default="single_frame")
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    inspection = relationship("Inspection", back_populates="incidents")
    worker = relationship("Worker", back_populates="incidents")


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(128), nullable=False, index=True)
    model_version = Column(String(64), nullable=False)
    model_role = Column(String(64), nullable=False, default="cnn_detector")
    precision = Column(Float, nullable=True)
    recall = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    map50 = Column(Float, nullable=True)
    map50_95 = Column(Float, nullable=True)
    inference_latency_ms = Column(Float, nullable=True)
    evaluation_dataset = Column(String(255), nullable=False)
    extra_metrics_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class SystemSetting(Base):
    __tablename__ = "system_settings"

    id = Column(Integer, primary_key=True, index=True)
    setting_key = Column(String(128), unique=True, nullable=False, index=True)
    setting_value = Column(Text, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
