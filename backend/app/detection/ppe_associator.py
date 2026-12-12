"""Worker-level PPE spatial association and visibility verification."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


PPE_ITEMS = ("helmet", "vest", "gloves", "boots", "goggles")

CLASS_ALIASES = {
    "person": "person",
    "worker": "person",
    "helmet": "helmet",
    "hardhat": "helmet",
    "vest": "vest",
    "safety_vest": "vest",
    "gloves": "gloves",
    "glove": "gloves",
    "boots": "boots",
    "boot": "boots",
    "goggles": "goggles",
    "goggle": "goggles",
    "no_helmet": "no_helmet",
    "no-helmet": "no_helmet",
    "no_vest": "no_vest",
    "no-vest": "no_vest",
    "no_gloves": "no_gloves",
    "no-gloves": "no_gloves",
    "no_boots": "no_boots",
    "no-boots": "no_boots",
    "no_goggles": "no_goggles",
    "no_goggle": "no_goggles",
    "no-goggles": "no_goggles",
    "forklift": "forklift",
}

POSITIVE_TO_ITEM = {
    "helmet": "helmet",
    "vest": "vest",
    "gloves": "gloves",
    "boots": "boots",
    "goggles": "goggles",
}

NEGATIVE_TO_ITEM = {
    "no_helmet": "helmet",
    "no_vest": "vest",
    "no_gloves": "gloves",
    "no_boots": "boots",
    "no_goggles": "goggles",
}


def normalize_class_name(raw_name: str) -> str:
    key = raw_name.strip().lower().replace(" ", "_")
    return CLASS_ALIASES.get(key, key)


@dataclass
class RawDetection:
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    tracking_id: Optional[int] = None

    def __post_init__(self):
        self.class_name = normalize_class_name(self.class_name)


@dataclass
class PPEItemEvaluation:
    item: str
    status: str  # present | missing | uncertain | not_required
    confidence: float
    visibility_sufficient: bool
    reason: str
    matched_class: Optional[str] = None
    matched_bbox: Optional[Tuple[float, float, float, float]] = None


@dataclass
class WorkerAssessment:
    worker_index: int
    tracking_id: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    ppe_status: Dict[str, PPEItemEvaluation] = field(default_factory=dict)
    visibility_status: str = "sufficient"
    compliance_status: str = "compliant"  # compliant | violation | review_required
    near_forklift: bool = False


def _bbox_area(b: Tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection_area(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _ioa(inner: Tuple[float, float, float, float], region: Tuple[float, float, float, float]) -> float:
    """Intersection over inner detection box area."""
    area = _bbox_area(inner)
    if area <= 1e-6:
        return 0.0
    return _intersection_area(inner, region) / area


def _center(b: Tuple[float, float, float, float]) -> Tuple[float, float]:
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def _point_in_box(pt: Tuple[float, float], box: Tuple[float, float, float, float]) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def estimate_body_regions(
    person_bbox: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
) -> Dict[str, Tuple[float, float, float, float]]:
    """Estimate anatomical body regions inside/around a detected worker bounding box."""
    x1, y1, x2, y2 = person_bbox
    pw = max(1.0, x2 - x1)
    ph = max(1.0, y2 - y1)

    def clamp_box(bx1: float, by1: float, bx2: float, by2: float) -> Tuple[float, float, float, float]:
        return (
            max(0.0, bx1),
            max(0.0, by1),
            min(float(img_w), bx2),
            min(float(img_h), by2),
        )

    return {
        "helmet": clamp_box(x1 - 0.06 * pw, y1 - 0.10 * ph, x2 + 0.06 * pw, y1 + 0.28 * ph),
        "goggles": clamp_box(x1 + 0.08 * pw, y1 + 0.02 * ph, x2 - 0.08 * pw, y1 + 0.24 * ph),
        "vest": clamp_box(x1 - 0.04 * pw, y1 + 0.16 * ph, x2 + 0.04 * pw, y1 + 0.65 * ph),
        "gloves": clamp_box(x1 - 0.12 * pw, y1 + 0.20 * ph, x2 + 0.12 * pw, y1 + 0.74 * ph),
        "boots": clamp_box(x1 - 0.05 * pw, y1 + 0.72 * ph, x2 + 0.05 * pw, y2 + 0.06 * ph),
    }


def check_region_visibility(
    person_bbox: Tuple[float, float, float, float],
    all_persons: List[Tuple[int, Tuple[float, float, float, float]]],
    person_idx: int,
    img_w: int,
    img_h: int,
) -> Dict[str, Tuple[bool, str]]:
    """Determine whether each body region is sufficiently visible (not clipped, too small, or heavily occluded)."""
    x1, y1, x2, y2 = person_bbox
    pw = max(1.0, x2 - x1)
    ph = max(1.0, y2 - y1)
    aspect = ph / pw

    edge_margin_x = max(3.0, 0.005 * img_w)
    edge_margin_y = max(3.0, 0.005 * img_h)

    top_clipped = y1 <= edge_margin_y and aspect < 2.1
    bottom_clipped = y2 >= (img_h - edge_margin_y) and aspect < 2.05
    side_clipped = (x1 <= edge_margin_x or x2 >= (img_w - edge_margin_x)) and aspect > 2.6
    too_small_coarse = pw < 24 or ph < 48
    too_small_fine = pw < 38 or ph < 75

    regions = estimate_body_regions(person_bbox, img_w, img_h)
    visibility: Dict[str, Tuple[bool, str]] = {}

    for item in PPE_ITEMS:
        reg = regions[item]
        if too_small_coarse:
            visibility[item] = (False, "Insufficient visibility — worker bounding box too small/distant.")
            continue

        if item in ("helmet", "goggles") and top_clipped:
            visibility[item] = (False, "Insufficient visibility — head region clipped at top frame boundary.")
            continue

        if item == "boots" and bottom_clipped:
            visibility[item] = (False, "Insufficient visibility — lower body/feet outside or clipped by camera frame.")
            continue

        if item in ("gloves", "boots", "goggles") and too_small_fine:
            visibility[item] = (False, f"Insufficient visibility — resolution too low for reliable {item} verification.")
            continue

        if item == "gloves" and side_clipped:
            visibility[item] = (False, "Insufficient visibility — lateral arm region clipped at frame edge.")
            continue

        # Check occlusion by another worker's bounding box overlapping this specific body region heavily
        occluded = False
        reg_area = _bbox_area(reg)
        if reg_area > 0:
            for other_idx, other_box in all_persons:
                if other_idx == person_idx:
                    continue
                inter = _intersection_area(reg, other_box)
                # If another person box covers >60% of this region AND has larger/foreground bbox (lower y2)
                if inter / reg_area > 0.60 and other_box[3] > y2 + 0.03 * ph:
                    occluded = True
                    break

        if occluded:
            visibility[item] = (False, f"Insufficient visibility — {item} region occluded by foreground worker.")
        else:
            visibility[item] = (True, "Sufficient visibility.")

    return visibility


def associate_worker_ppe(
    detections: List[RawDetection],
    img_w: int,
    img_h: int,
    required_ppe: Optional[Dict[str, bool]] = None,
    confidence_threshold: float = 0.35,
) -> Tuple[List[WorkerAssessment], List[RawDetection]]:
    """
    Associate PPE and missing-PPE detections with individual workers using anatomical regions,
    exclusive best-match assignment, and visibility checks.
    """
    if required_ppe is None:
        required_ppe = {
            "helmet": True,
            "vest": True,
            "gloves": False,
            "boots": False,
            "goggles": False,
        }

    persons = [d for d in detections if d.class_name == "person" and d.confidence >= confidence_threshold]
    ppe_dets = [
        d
        for d in detections
        if (d.class_name in POSITIVE_TO_ITEM or d.class_name in NEGATIVE_TO_ITEM)
        and d.confidence >= max(0.20, confidence_threshold * 0.8)
    ]
    forklifts = [d for d in detections if d.class_name == "forklift" and d.confidence >= confidence_threshold]

    person_boxes = [(idx, (p.x1, p.y1, p.x2, p.y2)) for idx, p in enumerate(persons)]
    person_regions = [estimate_body_regions(box, img_w, img_h) for _, box in person_boxes]
    person_vis = [check_region_visibility(box, person_boxes, idx, img_w, img_h) for idx, box in person_boxes]

    # Exclusive assignment: each PPE / no-PPE detection maps to at most one worker
    # worker_idx -> item -> list of (polarity, RawDetection, match_score)
    assigned: Dict[int, Dict[str, List[Tuple[str, RawDetection, float]]]] = {
        idx: {item: [] for item in PPE_ITEMS} for idx in range(len(persons))
    }

    for det in ppe_dets:
        if det.class_name in POSITIVE_TO_ITEM:
            item = POSITIVE_TO_ITEM[det.class_name]
            polarity = "positive"
        else:
            item = NEGATIVE_TO_ITEM[det.class_name]
            polarity = "negative"

        det_box = (det.x1, det.y1, det.x2, det.y2)
        det_c = _center(det_box)

        best_idx = None
        best_score = 0.0

        for idx, _pbox in person_boxes:
            reg = person_regions[idx][item]
            ioa_val = _ioa(det_box, reg)
            center_inside = _point_in_box(det_c, reg)
            if ioa_val < 0.20 and not center_inside:
                continue

            reg_c = _center(reg)
            diag = max(1.0, ((reg[2] - reg[0]) ** 2 + (reg[3] - reg[1]) ** 2) ** 0.5)
            dist = ((det_c[0] - reg_c[0]) ** 2 + (det_c[1] - reg_c[1]) ** 2) ** 0.5
            dist_score = max(0.0, 1.0 - dist / diag)
            score = 0.65 * ioa_val + 0.35 * dist_score
            if center_inside:
                score += 0.15

            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx is not None and best_score >= 0.25:
            assigned[best_idx][item].append((polarity, det, best_score))

    assessments: List[WorkerAssessment] = []
    for idx, p in enumerate(persons):
        pbox = (p.x1, p.y1, p.x2, p.y2)
        track_id = p.tracking_id if p.tracking_id is not None else (idx + 1)

        # Forklift proximity check
        near_forklift = False
        for fk in forklifts:
            fbox = (fk.x1, fk.y1, fk.x2, fk.y2)
            fw = max(1.0, fbox[2] - fbox[0])
            expanded_fbox = (fbox[0] - 0.35 * fw, fbox[1] - 0.2 * fw, fbox[2] + 0.35 * fw, fbox[3] + 0.2 * fw)
            if _intersection_area(pbox, expanded_fbox) > 0:
                near_forklift = True
                break

        ppe_evals: Dict[str, PPEItemEvaluation] = {}
        has_violation = False
        has_uncertain = False
        uncertain_reasons: List[str] = []

        for item in PPE_ITEMS:
            vis_ok, vis_reason = person_vis[idx][item]
            is_required = bool(required_ppe.get(item, False))
            matches = assigned[idx][item]

            positives = [m for m in matches if m[0] == "positive" and m[1].confidence >= confidence_threshold]
            negatives = [m for m in matches if m[0] == "negative" and m[1].confidence >= confidence_threshold]

            best_pos = max(positives, key=lambda x: x[1].confidence, default=None)
            best_neg = max(negatives, key=lambda x: x[1].confidence, default=None)

            if best_pos and best_neg:
                # Conflicting positive and negative evidence on the same body region
                pos_conf = best_pos[1].confidence
                neg_conf = best_neg[1].confidence
                if pos_conf >= neg_conf + 0.15:
                    ppe_evals[item] = PPEItemEvaluation(
                        item=item,
                        status="present",
                        confidence=round(pos_conf, 4),
                        visibility_sufficient=vis_ok,
                        reason=f"{item.title()} detected with higher confidence than negative class.",
                        matched_class=best_pos[1].class_name,
                        matched_bbox=(best_pos[1].x1, best_pos[1].y1, best_pos[1].x2, best_pos[1].y2),
                    )
                elif neg_conf >= pos_conf + 0.15 and vis_ok:
                    ppe_evals[item] = PPEItemEvaluation(
                        item=item,
                        status="missing",
                        confidence=round(neg_conf, 4),
                        visibility_sufficient=vis_ok,
                        reason=f"Missing {item} ({best_neg[1].class_name}) detected on visible region.",
                        matched_class=best_neg[1].class_name,
                        matched_bbox=(best_neg[1].x1, best_neg[1].y1, best_neg[1].x2, best_neg[1].y2),
                    )
                    if is_required:
                        has_violation = True
                else:
                    ppe_evals[item] = PPEItemEvaluation(
                        item=item,
                        status="uncertain",
                        confidence=round(max(pos_conf, neg_conf), 4),
                        visibility_sufficient=vis_ok,
                        reason="Conflicting PPE detections — manual review required.",
                    )
                    if is_required:
                        has_uncertain = True
                        uncertain_reasons.append(f"conflicting_{item}")
            elif best_pos:
                pos_det = best_pos[1]
                ppe_evals[item] = PPEItemEvaluation(
                    item=item,
                    status="present",
                    confidence=round(pos_det.confidence, 4),
                    visibility_sufficient=vis_ok,
                    reason=f"{item.title()} detected in anatomical {item} region.",
                    matched_class=pos_det.class_name,
                    matched_bbox=(pos_det.x1, pos_det.y1, pos_det.x2, pos_det.y2),
                )
            elif best_neg:
                neg_det = best_neg[1]
                if not vis_ok:
                    ppe_evals[item] = PPEItemEvaluation(
                        item=item,
                        status="uncertain",
                        confidence=round(neg_det.confidence, 4),
                        visibility_sufficient=False,
                        reason="Insufficient visibility — manual review required.",
                        matched_class=neg_det.class_name,
                        matched_bbox=(neg_det.x1, neg_det.y1, neg_det.x2, neg_det.y2),
                    )
                    if is_required:
                        has_uncertain = True
                        uncertain_reasons.append(f"occluded_{item}")
                else:
                    ppe_evals[item] = PPEItemEvaluation(
                        item=item,
                        status="missing",
                        confidence=round(neg_det.confidence, 4),
                        visibility_sufficient=True,
                        reason=f"Visible missing {item} ({neg_det.class_name}) detected.",
                        matched_class=neg_det.class_name,
                        matched_bbox=(neg_det.x1, neg_det.y1, neg_det.x2, neg_det.y2),
                    )
                    if is_required:
                        has_violation = True
            else:
                if not is_required:
                    ppe_evals[item] = PPEItemEvaluation(
                        item=item,
                        status="not_required" if vis_ok else "uncertain",
                        confidence=0.0,
                        visibility_sufficient=vis_ok,
                        reason="Not marked required by active site policy." if vis_ok else vis_reason,
                    )
                elif not vis_ok:
                    ppe_evals[item] = PPEItemEvaluation(
                        item=item,
                        status="uncertain",
                        confidence=0.0,
                        visibility_sufficient=False,
                        reason="Insufficient visibility — manual review required.",
                    )
                    has_uncertain = True
                    uncertain_reasons.append(f"low_vis_{item}")
                else:
                    # Region is visible and required PPE was not detected, nor was explicit no_<item> detected.
                    # To reduce false alarms, mark as uncertain for review rather than auto-claiming confirmed violation.
                    ppe_evals[item] = PPEItemEvaluation(
                        item=item,
                        status="uncertain",
                        confidence=round(p.confidence * 0.5, 4),
                        visibility_sufficient=True,
                        reason=f"Required {item} not detected in visible region — manual review required.",
                    )
                    has_uncertain = True
                    uncertain_reasons.append(f"unverified_{item}")

        if has_violation:
            comp_status = "violation"
        elif has_uncertain:
            comp_status = "review_required"
        else:
            comp_status = "compliant"

        vis_summary = "sufficient" if not uncertain_reasons else f"Insufficient visibility — manual review required ({', '.join(uncertain_reasons)})"

        assessments.append(
            WorkerAssessment(
                worker_index=idx,
                tracking_id=track_id,
                bbox=pbox,
                confidence=round(p.confidence, 4),
                ppe_status=ppe_evals,
                visibility_status=vis_summary,
                compliance_status=comp_status,
                near_forklift=near_forklift,
            )
        )

    return assessments, forklifts
