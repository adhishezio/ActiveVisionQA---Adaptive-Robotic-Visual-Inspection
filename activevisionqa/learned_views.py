"""Portable inference for a PyTorch-trained view-readability MLP.

Exported JSON weights keep ROS on system Python. No pickle loading and no
PyTorch runtime dependency in the robot process. Scores are uncalibrated.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

FEATURE_VERSION = "avqa_view_geometry_v1"
FEATURE_NAMES = ("predicted_visible_fraction", "label_edge_scaled", "incidence_cosine",
                 "distance_scaled", "target_direction_x", "target_direction_y")


def feature_vector(features: dict) -> np.ndarray:
    """Use predicted candidate geometry only; never identifiers or future pixels."""
    values = np.asarray([features['predicted_visible_fraction'],
        features['projected_min_label_edge_px']/150., features['incidence_cosine'],
        features['camera_target_distance_m']/.5, features['target_direction_x'],
        features['target_direction_y']], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite learned-view features")
    return values


class ViewModel:
    """Strictly shaped 6-16-8-1 ReLU network with training-support fallback."""

    def __init__(self, data: dict):
        if data.get('feature_version') != FEATURE_VERSION or data.get('feature_names') != list(FEATURE_NAMES):
            raise ValueError("Unsupported view-model features")
        self.data = data
        self.mean = np.asarray(data['mean'], float)
        self.scale = np.asarray(data['scale'], float)
        self.low, self.high = np.asarray(data['minimum'], float), np.asarray(data['maximum'], float)
        if any(a.shape != (6,) or not np.isfinite(a).all() for a in (self.mean,self.scale,self.low,self.high)):
            raise ValueError("Invalid view-model normalization")
        if np.any(self.scale <= 0) or np.any(self.low > self.high):
            raise ValueError("Invalid view-model feature support")
        self.layers = [(np.asarray(row['weight'], float), np.asarray(row['bias'], float)) for row in data['layers']]
        shapes = [(16,6),(8,16),(1,8)]
        if len(self.layers) != 3 or any(w.shape != shape or b.shape != (shape[0],)
                or not np.isfinite(w).all() or not np.isfinite(b).all()
                for (w,b),shape in zip(self.layers,shapes)):
            raise ValueError("Invalid view-model architecture/weights")

    @classmethod
    def load(cls, path: str | Path) -> 'ViewModel':
        """Load a bounded, versioned JSON artifact; no executable serialization."""
        path = Path(path)
        if path.stat().st_size > 1_000_000:
            raise ValueError("Unexpectedly large view model")
        return cls(json.loads(path.read_text()))

    def evaluate(self, features: dict) -> dict:
        """Return a raw neural ranking score and whether features are supported."""
        x = feature_vector(features)
        margin = np.maximum(.15, .2*(self.high-self.low))
        supported = bool(np.all(x >= self.low-margin) and np.all(x <= self.high+margin))
        value = (x-self.mean)/self.scale
        for i,(weight,bias) in enumerate(self.layers):
            value = weight @ value+bias
            if i < 2:
                value = np.maximum(value,0.)
        probability = float(1./(1.+np.exp(-np.clip(value[0],-60.,60.))))
        return {'readability_score_uncalibrated':probability, 'within_training_support':supported,
                'model_status':'learned_ranking' if supported else 'outside_training_support_fallback'}

    def sha256(self) -> str:
        """Canonical content identity used in observation/action records."""
        return hashlib.sha256(json.dumps(self.data,sort_keys=True,allow_nan=False).encode()).hexdigest()
