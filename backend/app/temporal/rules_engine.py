"""Configurable Safety Rules and Violation Severity Engine."""

from typing import Dict, List, Optional

from app.detection.ppe_associator import PPE_ITEMS, WorkerAssessment

DEFAULT_SEVERITY_MAPPING = {
    "no_helmet": "high",
    "no_vest": "high",
    "no_gloves": "medium",
    "no_boots": "medium",
    "no_goggles": "medium",
    "forklift_proximity_violation": "critical",
    "uncertain_ppe": "review_required",
    "scene_anomaly": "review_required",
}

CORRECTIVE_ACTIONS = {
    "no_helmet": "Ensure worker wears an ANSI/EN-certified safety helmet with chin strap secured before entering active zone.",
    "no_vest": "Require high-visibility Class 2/3 reflective safety vest prior to site entry.",
    "no_gloves": "Equip worker with task-appropriate cut/impact-resistant protective gloves.",
    "no_boots": "Verify steel-toe or composite-toe safety footwear before continuing site operations.",
    "no_goggles": "Provide ANSI Z87.1 protective eye goggles for dust/debris hazard mitigation.",
    "forklift_proximity_violation": "Halt mobile equipment approach immediately; enforce high-vis PPE and spotter clearance around forklift.",
    "uncertain_ppe": "Conduct manual visual inspection of camera evidence due to partial occlusion or low detection confidence.",
    "scene_anomaly": "Inspect scene anomaly region for unrecognized hazards, spills, or obstructed pathways.",
}


def generate_worker_incident_candidates(
    assessment: WorkerAssessment,
    required_ppe: Dict[str, bool],
    severity_mapping: Optional[Dict[str, str]] = None,
    restricted_zone_enabled: bool = False,
) -> List[Dict]:
    """Convert a WorkerAssessment into structured incident candidates according to configurable rules."""
    sev_map = {**DEFAULT_SEVERITY_MAPPING, **(severity_mapping or {})}
    incidents: List[Dict] = []

    for item in PPE_ITEMS:
        if not required_ppe.get(item, False):
            continue
        eval_res = assessment.ppe_status.get(item)
        if not eval_res:
            continue

        if eval_res.status == "missing":
            vtype = f"no_{item}"
            severity = sev_map.get(vtype, "high" if item in ("helmet", "vest") else "medium")
            if (assessment.near_forklift or restricted_zone_enabled) and eval_res.visibility_sufficient:
                severity = "critical"
                vtype_label = f"{vtype}_danger_zone" if restricted_zone_enabled else "forklift_proximity_violation"
                action = CORRECTIVE_ACTIONS.get("forklift_proximity_violation", CORRECTIVE_ACTIONS[vtype])
            else:
                vtype_label = vtype
                action = CORRECTIVE_ACTIONS.get(vtype, "Enforce mandatory PPE compliance.")

            incidents.append(
                {
                    "worker_tracking_id": assessment.tracking_id,
                    "violation_type": vtype_label,
                    "severity": severity,
                    "confidence": eval_res.confidence,
                    "visibility_status": "sufficient",
                    "review_status": "pending_review",
                    "corrective_action": action,
                    "reason": eval_res.reason,
                    "bbox": assessment.bbox,
                }
            )
        elif eval_res.status == "uncertain":
            incidents.append(
                {
                    "worker_tracking_id": assessment.tracking_id,
                    "violation_type": f"uncertain_{item}",
                    "severity": sev_map.get("uncertain_ppe", "review_required"),
                    "confidence": eval_res.confidence,
                    "visibility_status": "insufficient" if not eval_res.visibility_sufficient else "uncertain",
                    "review_status": "pending_review",
                    "corrective_action": CORRECTIVE_ACTIONS["uncertain_ppe"],
                    "reason": eval_res.reason,
                    "bbox": assessment.bbox,
                }
            )

    return incidents
