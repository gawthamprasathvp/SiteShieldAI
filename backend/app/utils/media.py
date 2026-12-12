"""Media validation, safe file storage, and ffmpeg video transcoding utilities."""

import logging
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

logger = logging.getLogger("siteshield.media")

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov"}


def validate_and_save_upload(
    content: bytes,
    original_filename: str,
    upload_dir: Path,
    allowed_exts: set,
    max_size_mb: int,
) -> Path:
    """Validate extension, non-empty size, and save original uploaded media safely."""
    ext = Path(original_filename or "").suffix.lower()
    if ext not in allowed_exts:
        raise ValueError(f"Unsupported file extension '{ext}'. Allowed: {sorted(allowed_exts)}")

    size_bytes = len(content)
    if size_bytes == 0:
        raise ValueError("Uploaded file is empty.")
    if size_bytes > max_size_mb * 1024 * 1024:
        raise ValueError(f"File exceeds maximum allowed size of {max_size_mb} MB.")

    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}{ext}"
    dest = upload_dir / safe_name
    dest.write_bytes(content)
    return dest


def read_and_validate_image(image_path: Path) -> np.ndarray:
    """Read image via OpenCV and verify it is non-corrupted."""
    img = cv2.imread(str(image_path))
    if img is None or img.size == 0 or img.shape[0] < 8 or img.shape[1] < 8:
        raise ValueError("Uploaded image appears corrupted or unreadable.")
    return img


def validate_video_file(video_path: Path) -> Tuple[int, float, int, int]:
    """Verify video opens cleanly in OpenCV and return (frame_count, fps, width, height)."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError("Uploaded video could not be opened (corrupted or unsupported codec).")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ret, frame = cap.read()
        if not ret or frame is None or width <= 0 or height <= 0:
            raise ValueError("Video stream contains no readable frames.")
        if fps <= 0.1 or fps > 240:
            fps = 25.0
        return max(1, frame_count), fps, width, height
    finally:
        cap.release()


def transcode_to_h264_mp4(raw_mp4: Path, final_mp4: Path) -> Path:
    """
    Re-encode OpenCV mp4v output to browser-compatible H.264 MP4 using ffmpeg when available.
    Falls back to raw_mp4 if ffmpeg is unavailable or fails.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        logger.warning("ffmpeg not found on PATH; serving raw OpenCV MP4.")
        if raw_mp4 != final_mp4:
            shutil.move(str(raw_mp4), str(final_mp4))
        return final_mp4

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_mp4),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode == 0 and final_mp4.exists() and final_mp4.stat().st_size > 0:
            raw_mp4.unlink(missing_ok=True)
            return final_mp4
        logger.warning("ffmpeg transcode failed (code %s): %s", proc.returncode, proc.stderr[:300])
    except Exception as exc:
        logger.warning("ffmpeg execution error: %s", exc)

    if raw_mp4 != final_mp4 and raw_mp4.exists():
        shutil.move(str(raw_mp4), str(final_mp4))
    return final_mp4
