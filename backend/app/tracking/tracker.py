"""Multi-object worker tracking utilities (Ultralytics ByteTrack + IoU fallback)."""

from typing import Dict, List, Tuple

from app.detection.ppe_associator import RawDetection


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


class SimpleIoUTracker:
    """
    Lightweight deterministic IoU tracker used when detections are supplied externally
    (e.g., unit tests or fallback when tracker IDs are unavailable).
    """

    def __init__(self, iou_threshold: float = 0.30, max_missed: int = 10):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.next_id = 1
        self.tracks: Dict[int, Dict] = {}

    def assign_ids(self, detections: List[RawDetection], frame_idx: int) -> List[RawDetection]:
        persons = [d for d in detections if d.class_name == "person"]
        unmatched_tracks = set(self.tracks.keys())
        assignments: Dict[int, int] = {}

        # Greedy highest-IoU matching
        pairs = []
        for p_idx, p in enumerate(persons):
            pbox = (p.x1, p.y1, p.x2, p.y2)
            for tid, tr in self.tracks.items():
                score = _iou(pbox, tr["bbox"])
                if score >= self.iou_threshold:
                    pairs.append((score, p_idx, tid))
        pairs.sort(reverse=True, key=lambda x: x[0])

        matched_persons = set()
        for _score, p_idx, tid in pairs:
            if p_idx in matched_persons or tid not in unmatched_tracks:
                continue
            matched_persons.add(p_idx)
            unmatched_tracks.remove(tid)
            assignments[p_idx] = tid
            p = persons[p_idx]
            self.tracks[tid] = {"bbox": (p.x1, p.y1, p.x2, p.y2), "last_frame": frame_idx}

        for p_idx, p in enumerate(persons):
            if p_idx in assignments:
                p.tracking_id = assignments[p_idx]
            else:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"bbox": (p.x1, p.y1, p.x2, p.y2), "last_frame": frame_idx}
                p.tracking_id = tid

        # Prune stale tracks
        stale = [tid for tid, tr in self.tracks.items() if frame_idx - tr["last_frame"] > self.max_missed]
        for tid in stale:
            del self.tracks[tid]

        return detections
