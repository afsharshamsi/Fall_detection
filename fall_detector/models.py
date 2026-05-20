from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class TrackObservation:
    frame_idx: int
    track_id: int
    bbox_xyxy: np.ndarray
    bbox_conf: float
    keypoints_xy: np.ndarray
    keypoints_conf: np.ndarray
    frame_width: int
    frame_height: int

    @property
    def bbox_area_ratio(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
        return area / float(self.frame_width * self.frame_height)


@dataclass
class VideoTracks:
    video_path: str
    fps: float
    frame_count: int
    frame_width: int
    frame_height: int
    tracks: Dict[int, List[TrackObservation]] = field(default_factory=dict)


@dataclass
class TrackFeatures:
    frame_indices: np.ndarray
    center_y: np.ndarray
    center_y_smooth: np.ndarray
    lowest_y: np.ndarray
    lowest_y_smooth: np.ndarray
    body_height: np.ndarray
    body_height_smooth: np.ndarray
    v_y: np.ndarray
    mean_kp_conf: np.ndarray
    baseline_height: float


@dataclass
class FallDecision:
    label: str
    confidence: float
    event_frame: Optional[int]
    reason: str
    metrics: Dict[str, float]
