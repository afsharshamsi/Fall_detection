from dataclasses import dataclass
from pathlib import Path


@dataclass
class FallDetectionConfig:
    model_path: Path = Path("yolo11n-pose.pt")
    det_conf: float = 0.25
    det_iou: float = 0.5
    tracker_cfg: str = "bytetrack.yaml"

    min_visible_keypoints: int = 5
    keypoint_conf_threshold: float = 0.35
    min_bbox_area_ratio: float = 0.002
    min_track_frames: int = 12

    smooth_window: int = 5

    velocity_threshold_px_s: float = 140.0
    min_rapid_frames: int = 2
    displacement_min_ratio: float = 0.12
    displacement_min_px: float = 25.0
    event_window_seconds: float = 1.0
    persistence_seconds: float = 0.8
    baseline_seconds: float = 1.2
    collapse_ratio_threshold: float = 0.68
    near_floor_margin_ratio: float = 0.1
    floor_percentile: float = 95.0

    save_debug_csv: bool = True
    save_result_video: bool = True
    output_dir: Path = Path("outputs")
