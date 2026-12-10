"""Conservative agreement across geometrically distinct inspection views."""

from dataclasses import dataclass
import math

import numpy as np

from .models import Evidence, Outcome, Pose


def view_separation(a: Pose, b: Pose, target) -> tuple[float, float]:
    """Translation in meters and target-relative parallax in radians."""
    if a.frame_id != b.frame_id:
        raise ValueError("Consensus poses require the same world frame")
    x, y = np.asarray(a.position)-target, np.asarray(b.position)-target
    denominator = float(np.linalg.norm(x)*np.linalg.norm(y))
    if denominator <= 1e-12:
        raise ValueError("Camera cannot coincide with the inspection target")
    return float(np.linalg.norm(x-y)), math.acos(float(np.clip(np.dot(x, y)/denominator, -1., 1.)))


@dataclass(frozen=True)
class ConsensusResult:
    outcome: Outcome
    reason: str
    confirmations: int
    required: int


class EvidenceConsensus:
    """Require matching identifiers, distinct viewpoints and increasing stamps.

    Agreement is an engineering gate, not a probability calibration or a claim
    that OCR errors from different views are statistically independent.
    """

    def __init__(self, required: int, target, min_translation: float, min_parallax: float):
        self.required = required
        self.target = np.asarray(target, float)
        self.min_translation, self.min_parallax = min_translation, min_parallax
        self.signature = None
        self.poses: list[Pose] = []
        self.last_stamp = -math.inf

    def observe(self, evidence: Evidence, pose: Pose, stamp: float) -> ConsensusResult:
        """Add actual inspector output; never fill unreadable IDs from metadata."""
        if not math.isfinite(stamp) or stamp <= self.last_stamp:
            return ConsensusResult(Outcome.ESCALATE, "nonmonotonic_evidence_timestamp", len(self.poses), self.required)
        self.last_stamp = stamp
        if evidence.outcome not in (Outcome.ACCEPT, Outcome.REJECT):
            return ConsensusResult(evidence.outcome, evidence.reason, len(self.poses), self.required)
        if self.required == 1:
            return ConsensusResult(evidence.outcome, evidence.reason, 1, 1)
        identifier = ("text", evidence.text) if evidence.text else ("marker", evidence.identifiers)
        if not evidence.text and len(evidence.identifiers) != 1:
            return ConsensusResult(Outcome.ESCALATE, "missing_unique_observed_identifier", len(self.poses), self.required)
        signature = (evidence.outcome, identifier)
        if self.signature is not None and signature != self.signature:
            return ConsensusResult(Outcome.ESCALATE, "contradictory_visual_evidence", len(self.poses), self.required)
        self.signature = signature
        independent = all(distance >= self.min_translation and angle >= self.min_parallax
                          for distance, angle in (view_separation(pose, old, self.target) for old in self.poses))
        if independent:
            self.poses.append(pose)
        if len(self.poses) >= self.required:
            return ConsensusResult(evidence.outcome, "independent_views_agree", len(self.poses), self.required)
        return ConsensusResult(Outcome.REINSPECT, "confirmation_required", len(self.poses), self.required)
