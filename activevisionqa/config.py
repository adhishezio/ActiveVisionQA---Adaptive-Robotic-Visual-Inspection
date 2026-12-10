"""Validated configuration, shared with the simulator's workcell generator."""

from dataclasses import dataclass
import json
import math
import re
from pathlib import Path
from typing import Any

from .candidates import camera_candidates
from .models import Viewpoint

POLICY_FIELDS = ("max_views", "selection_policy", "max_episode_seconds", "max_candidate_previews",
                 "min_predicted_visibility", "view_visibility_weight", "view_resolution_weight",
                 "view_duration_weight", "view_path_weight", "view_novelty_weight",
                 "candidate_mode", "candidate_radius_m", "sequence_order", "min_confirmations",
                 "min_confirmation_translation_m", "min_confirmation_parallax_rad")


@dataclass(frozen=True)
class Config:
    scene_seed: int = 42
    roi_inset_px: int = 0
    candidate_mode: str = "fixed"
    candidate_radius_m: float = .34
    sequence_order: tuple[int, ...] = ()
    min_confirmations: int = 1
    min_confirmation_translation_m: float = .025
    min_confirmation_parallax_rad: float = .15
    # Axis-aligned world boxes: center x/y/z and size x/y/z, in meters.
    extra_boxes: tuple[tuple[float, ...], ...] = ()
    selection_policy: str = "sequence"
    max_episode_seconds: float = 60.
    max_candidate_previews: int = 4
    min_predicted_visibility: float = .95
    view_visibility_weight: float = 4.
    view_resolution_weight: float = 1.
    view_duration_weight: float = .08
    view_path_weight: float = .03
    view_novelty_weight: float = .2
    marking_kind: str = "aruco"
    expected_text: str = "AVQ-0427"
    surface_text: str | None = None
    marking_yaw_rad: float = 0.0
    light_scale: float = 1.0
    expected_id: int = 7
    marker_dictionary: str = "DICT_4X4_50"
    min_marker_edge_px: float = 55.0
    min_sharpness: float = 45.0
    max_views: int = 2
    image_timeout: float = 6.0
    world_frame: str = "world"
    optical_frame: str = "inspection_camera_optical_frame"
    camera_topic: str = "/inspection/camera/image_raw"
    camera_info_topic: str = "/inspection/camera/camera_info"
    group_name: str = "ur_manipulator"
    tool_frame: str = "tool0"
    velocity_scale: float = 0.15
    acceleration_scale: float = 0.15
    planning_seconds: float = 8.0
    execution_timeout: float = 45.0
    position_tolerance: float = 0.025
    orientation_tolerance: float = 0.12
    # Numerical IK seed only, never a commanded pose. UR joint order is
    # shoulder pan/lift, elbow, wrist 1/2/3; values are radians.
    ik_seed_positions: tuple[float, ...] = (-.74, -1.33, .92, -.78, -1.18, -.81)
    target: tuple[float, float, float] = (0.50, 0.0, 0.242)
    camera_positions: tuple[tuple[float, float, float], ...] = ((0.50, -0.18, 0.54), (0.50, 0.18, 0.54))
    workspace_min: tuple[float, float, float] = (-0.80, -0.80, 0.10)
    workspace_max: tuple[float, float, float] = (0.85, 0.80, 1.00)

    def __post_init__(self) -> None:
        if type(self.scene_seed) is not int or not 0 <= self.scene_seed < 2**31:
            raise ValueError('scene_seed must be a nonnegative 31-bit integer')
        if type(self.roi_inset_px) is not int or not 0<=self.roi_inset_px<=12:
            raise ValueError('roi_inset_px must be an integer in [0,12] canonical ROI pixels')
        if self.selection_policy not in ("sequence", "next_best_view"):
            raise ValueError("selection_policy must be sequence or next_best_view")
        if self.candidate_mode not in ("fixed", "hemisphere"):
            raise ValueError("candidate_mode must be fixed or hemisphere")
        if not math.isfinite(self.candidate_radius_m) or not .25 <= self.candidate_radius_m <= .5:
            raise ValueError("candidate_radius_m must be in [0.25, 0.5] meters")
        if type(self.max_candidate_previews) is not int or not 1 <= self.max_candidate_previews <= 16:
            raise ValueError("max_candidate_previews must be between 1 and 16")
        if not math.isfinite(self.max_episode_seconds) or self.max_episode_seconds <= 0:
            raise ValueError("max_episode_seconds must be finite and positive")
        if not math.isfinite(self.min_predicted_visibility) or not 0 < self.min_predicted_visibility <= 1:
            raise ValueError("min_predicted_visibility must be in (0, 1]")
        weights = (self.view_visibility_weight, self.view_resolution_weight, self.view_duration_weight,
                   self.view_path_weight, self.view_novelty_weight)
        if not all(math.isfinite(v) and v >= 0 for v in weights):
            raise ValueError("View-selection weights must be finite and nonnegative")
        if self.marking_kind not in ("aruco", "text"):
            raise ValueError("marking_kind must be aruco or text")
        if not isinstance(self.expected_text, str):
            raise ValueError("expected_text must be a string")
        for text in (self.expected_text, self.surface_text):
            if text is not None and (not isinstance(text, str) or not re.fullmatch(r"[A-Z0-9-]{4,12}", text)):
                raise ValueError("Text markings require 4..12 uppercase ASCII letters, digits or hyphens")
        if not math.isfinite(self.marking_yaw_rad) or abs(self.marking_yaw_rad) > math.pi:
            raise ValueError("Marking yaw must be finite radians in [-pi, pi]")
        if not math.isfinite(self.light_scale) or not .2 <= self.light_scale <= 1.5:
            raise ValueError("light_scale must be between 0.2 and 1.5")
        if type(self.expected_id) is not int or not 0 <= self.expected_id < 50 or self.marker_dictionary != "DICT_4X4_50":
            raise ValueError("The baseline uses DICT_4X4_50 and identifiers 0..49")
        if type(self.max_views) is not int or not 1 <= self.max_views <= 8:
            raise ValueError("max_views must be between 1 and 8")
        if type(self.min_confirmations) is not int or not 1 <= self.min_confirmations <= self.max_views:
            raise ValueError("min_confirmations must fit the observation budget")
        for value in (self.min_confirmation_translation_m, self.min_confirmation_parallax_rad):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Confirmation separation thresholds must be finite and positive")
        numeric = (self.min_marker_edge_px, self.min_sharpness, self.image_timeout,
                   self.planning_seconds, self.execution_timeout, self.position_tolerance,
                   self.orientation_tolerance)
        if any(not math.isfinite(v) or v <= 0 for v in numeric):
            raise ValueError("Thresholds and timeouts must be finite and positive")
        if not 0 < self.velocity_scale <= 0.3 or not 0 < self.acceleration_scale <= 0.3:
            raise ValueError("Demo motion scales must be positive and at most 0.3")
        if len(self.workspace_min) != 3 or len(self.workspace_max) != 3:
            raise ValueError("Workspace bounds must be 3-vectors")
        for low, high in zip(self.workspace_min, self.workspace_max):
            if not math.isfinite(low+high) or low >= high:
                raise ValueError("Invalid workspace bounds")
        if not 1 <= len(self.camera_positions) <= 32:
            raise ValueError("Provide 1..32 initial candidate camera positions")
        for point in self.camera_positions:
            if len(point) != 3 or any(not math.isfinite(v) for v in point):
                raise ValueError("Candidate camera positions must be finite 3-vectors")
        if len(self.target) != 3 or not all(math.isfinite(v) for v in self.target) or self.target[2] <= .08:
            raise ValueError("The part target must be a finite 3-vector above the floor")
        if not all((self.world_frame, self.optical_frame, self.tool_frame, self.group_name)):
            raise ValueError("Frame and group names cannot be empty")
        if len(self.ik_seed_positions) != 6 or not all(math.isfinite(v) for v in self.ik_seed_positions):
            raise ValueError("The UR IK seed must contain six finite joint positions")
        count = len(self.viewpoints())
        if self.max_views > count:
            raise ValueError("max_views must fit the bounded candidate list")
        if (len(set(self.sequence_order)) != len(self.sequence_order)
                or any(type(i) is not int or not 0 <= i < count for i in self.sequence_order)):
            raise ValueError("sequence_order needs unique valid zero-based candidate indices")
        if len(self.extra_boxes) > 12:
            raise ValueError("At most 12 extra workcell boxes are supported")
        for box in self.extra_boxes:
            if (len(box) != 6 or not all(math.isfinite(v) for v in box)
                    or not all(.001 <= v <= .5 for v in box[3:])
                    or not all(low <= center-size/2 and center+size/2 <= high
                               for center, size, low, high in zip(box[:3], box[3:], self.workspace_min, self.workspace_max))):
                raise ValueError("Extra boxes need bounded finite world centers and positive dimensions")

    def viewpoints(self) -> tuple[Viewpoint, ...]:
        """Return deterministic camera optical goals, expressed in meters."""
        return camera_candidates(self.camera_positions, self.target, self.world_frame,
                                 self.candidate_mode, self.candidate_radius_m)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        """Read a JSON config, rejecting unknown fields and invalid values."""
        if path is None:
            return cls()
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        """Validate an in-memory config using the same rules as JSON loading."""
        data = dict(data)
        for key in ("target", "workspace_min", "workspace_max", "ik_seed_positions", "sequence_order"):
            if key in data:
                data[key] = tuple(data[key])
        if "camera_positions" in data:
            data["camera_positions"] = tuple(tuple(p) for p in data["camera_positions"])
        if "extra_boxes" in data:
            data["extra_boxes"] = tuple(tuple(p) for p in data["extra_boxes"])
        return cls(**data)
