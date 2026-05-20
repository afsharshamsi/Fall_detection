from __future__ import annotations

from typing import List

import numpy as np

from .config import FallDetectionConfig
from .models import TrackFeatures, TrackObservation
from .signal_utils import interpolate_nans, moving_average

# COCO keypoint indices
TORSO_POINTS = [5, 6, 11, 12]  # shoulders + hips
LOWER_BODY_POINTS = [11, 12, 13, 14, 15, 16]  # hips, knees, ankles


def _mean_y(points_xy: np.ndarray, points_conf: np.ndarray, indices: List[int], conf_th: float) -> float:
    ys = []
    for idx in indices:
        if idx < len(points_conf) and points_conf[idx] >= conf_th:
            ys.append(points_xy[idx, 1])
    if not ys:
        return float("nan")
    return float(np.mean(ys))


def _max_y(points_xy: np.ndarray, points_conf: np.ndarray, indices: List[int], conf_th: float) -> float:
    ys = []
    for idx in indices:
        if idx < len(points_conf) and points_conf[idx] >= conf_th:
            ys.append(points_xy[idx, 1])
    if not ys:
        return float("nan")
    return float(np.max(ys))


def _body_height(points_xy: np.ndarray, points_conf: np.ndarray, conf_th: float) -> float:
    valid = points_conf >= conf_th
    if valid.sum() < 2:
        return float("nan")
    ys = points_xy[valid, 1]
    return float(np.max(ys) - np.min(ys))


def build_track_features(
    observations: List[TrackObservation],
    total_frames: int,
    fps: float,
    cfg: FallDetectionConfig,
) -> TrackFeatures:
    frame_indices = np.arange(total_frames, dtype=int)

    center_y = np.full(total_frames, np.nan, dtype=float)
    lowest_y = np.full(total_frames, np.nan, dtype=float)
    body_height = np.full(total_frames, np.nan, dtype=float)
    mean_kp_conf = np.full(total_frames, np.nan, dtype=float)

    for obs in observations:
        f = obs.frame_idx
        if f < 0 or f >= total_frames:
            continue
        center_y[f] = _mean_y(obs.keypoints_xy, obs.keypoints_conf, TORSO_POINTS, cfg.keypoint_conf_threshold)
        lowest_y[f] = _max_y(obs.keypoints_xy, obs.keypoints_conf, LOWER_BODY_POINTS, cfg.keypoint_conf_threshold)
        body_height[f] = _body_height(obs.keypoints_xy, obs.keypoints_conf, cfg.keypoint_conf_threshold)
        mean_kp_conf[f] = float(np.mean(obs.keypoints_conf))

    center_y_i = interpolate_nans(center_y)
    lowest_y_i = interpolate_nans(lowest_y)
    body_height_i = interpolate_nans(body_height)
    mean_kp_conf_i = interpolate_nans(mean_kp_conf)

    center_y_smooth = moving_average(center_y_i, cfg.smooth_window)
    lowest_y_smooth = moving_average(lowest_y_i, cfg.smooth_window)
    body_height_smooth = moving_average(body_height_i, cfg.smooth_window)

    v_y = np.diff(center_y_smooth, prepend=center_y_smooth[0]) * fps

    baseline_frames = max(1, int(cfg.baseline_seconds * fps))
    baseline_slice = body_height_smooth[:baseline_frames]
    baseline_height = float(np.nanmedian(baseline_slice))
    if np.isnan(baseline_height) or baseline_height <= 0:
        baseline_height = float(np.nanmedian(body_height_smooth))
    if np.isnan(baseline_height) or baseline_height <= 0:
        baseline_height = 1.0

    return TrackFeatures(
        frame_indices=frame_indices,
        center_y=center_y_i,
        center_y_smooth=center_y_smooth,
        lowest_y=lowest_y_i,
        lowest_y_smooth=lowest_y_smooth,
        body_height=body_height_i,
        body_height_smooth=body_height_smooth,
        v_y=v_y,
        mean_kp_conf=mean_kp_conf_i,
        baseline_height=baseline_height,
    )
