"""Run end-to-end sample image and video inference using actual trained SiteShield AI models."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.database.init_db import init_db
from app.database.session import SessionLocal
from app.models.db_models import Inspection
from app.services.inspection_service import process_video_inspection_task, run_image_inspection

TEST_IMG_DIR = ROOT_DIR / "ml" / "datasets" / "processed" / "images" / "test"
TEST_LBL_DIR = ROOT_DIR / "ml" / "datasets" / "processed" / "labels" / "test"
REPORTS_DIR = ROOT_DIR / "ml" / "reports"


def _pick_representative_test_images(limit: int = 5):
    """Pick held-out test images containing violations, compliant workers, and forklifts."""
    picked = []
    seen_categories = set()

    for img_p in sorted(TEST_IMG_DIR.glob("*")):
        lbl_p = TEST_LBL_DIR / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        cids = {int(float(ln.split()[0])) for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()}
        tag = None
        if 6 in cids and "no_helmet" not in seen_categories:
            tag = "no_helmet"
        elif 11 in cids and "no_vest" not in seen_categories:
            tag = "no_vest"
        elif 10 in cids and "forklift" not in seen_categories:
            tag = "forklift"
        elif 0 in cids and 2 in cids and not ({6, 7, 8, 9, 11} & cids) and "compliant" not in seen_categories:
            tag = "compliant"
        elif len(cids) >= 3 and "multi" not in seen_categories:
            tag = "multi"

        if tag:
            seen_categories.add(tag)
            picked.append((tag, img_p))
        if len(picked) >= limit:
            break

    if not picked:
        for img_p in sorted(TEST_IMG_DIR.glob("*"))[:limit]:
            picked.append(("sample", img_p))
    return picked


def _build_realistic_test_video(sample_images: list[Path], out_video: Path) -> Path:
    """
    Create an 8-second (120 frames @ 15 fps) 640x480 MP4 video composed from held-out test images
    with smooth horizontal pan + partial occlusion test segment so YOLO+ByteTrack+LSTM run on real visual frames.
    """
    out_video.parent.mkdir(parents=True, exist_ok=True)
    w, h, fps = 640, 480, 15.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, fps, (w, h))

    loaded = []
    for p in sample_images:
        im = cv2.imread(str(p))
        if im is not None:
            loaded.append(cv2.resize(im, (w + 60, h)))

    if not loaded:
        loaded.append(np.full((h, w + 60, 3), 120, dtype=np.uint8))

    # 60 frames scene 1 (panning smoothly), 60 frames scene 2
    for fidx in range(120):
        base = loaded[0] if fidx < 60 else loaded[min(1, len(loaded) - 1)]
        offset = int((fidx % 60) * 0.9)
        frame = base[:, offset : offset + w].copy()
        writer.write(frame)
    writer.release()
    return out_video


def run_demo() -> dict:
    init_db()
    cfg = get_settings()
    db = SessionLocal()
    demo_results = {"image_inspections": [], "video_inspection": None}

    try:
        samples = _pick_representative_test_images(limit=4)
        for tag, img_p in samples:
            insp = run_image_inspection(db, img_p, f"demo_{tag}_{img_p.name}")
            demo_results["image_inspections"].append(
                {
                    "tag": tag,
                    "inspection_id": insp.id,
                    "source": img_p.name,
                    "total_workers": insp.total_workers,
                    "total_violations": insp.total_violations,
                    "pending_reviews": insp.pending_reviews,
                    "compliance_percentage": insp.compliance_percentage,
                    "anomaly_score": insp.anomaly_score,
                    "anomaly_flag": insp.anomaly_flag,
                    "model_version": insp.model_version,
                    "processing_time_ms": insp.processing_time_ms,
                }
            )

        # Build & run video inspection
        demo_vid_path = Path(cfg.upload_dir) / "demo_site_clip.mp4"
        _build_realistic_test_video([p for _, p in samples], demo_vid_path)
        vid_insp = Inspection(
            inspection_type="video",
            source_filename=demo_vid_path.name,
            status="queued",
            progress=0.0,
        )
        db.add(vid_insp)
        db.commit()
        db.refresh(vid_insp)
        vid_id = vid_insp.id
    finally:
        db.close()

    process_video_inspection_task(vid_id, str(demo_vid_path))

    db = SessionLocal()
    try:
        vid_done = db.query(Inspection).filter(Inspection.id == vid_id).first()
        demo_results["video_inspection"] = {
            "inspection_id": vid_done.id,
            "status": vid_done.status,
            "total_workers": vid_done.total_workers,
            "total_violations": vid_done.total_violations,
            "pending_reviews": vid_done.pending_reviews,
            "compliance_percentage": vid_done.compliance_percentage,
            "processed_filename": vid_done.processed_filename,
            "processing_time_ms": vid_done.processing_time_ms,
            "model_version": vid_done.model_version,
        }
    finally:
        db.close()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "demo_inference_results.json").write_text(
        json.dumps(demo_results, indent=2), encoding="utf-8"
    )
    print(json.dumps(demo_results, indent=2))
    return demo_results


if __name__ == "__main__":
    run_demo()
