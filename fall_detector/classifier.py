from __future__ import annotations

from typing import Dict

import numpy as np

from .config import FallDetectionConfig
from .models import FallDecision, TrackFeatures
from .signal_utils import consecutive_true_runs


def _longest_true_run(mask: np.ndarray) -> int:
    longest = 0
    for s, e in consecutive_true_runs(mask):
        longest = max(longest, e - s + 1)
    return longest


def classify_fall(
    features: TrackFeatures,
    frame_height: int,
    fps: float,
    cfg: FallDetectionConfig,
) -> FallDecision:
    center = features.center_y_smooth
    lowest = features.lowest_y_smooth
    height = features.body_height_smooth
    vy = features.v_y

    if len(center) < max(10, cfg.min_track_frames):
        return FallDecision(
            label="no_fall",
            confidence=0.0,
            event_frame=None,
            reason="not_enough_frames",
            metrics={},
        )

    floor_y = float(np.nanpercentile(lowest, cfg.floor_percentile))
    near_floor_threshold = floor_y - (cfg.near_floor_margin_ratio * frame_height)
    near_floor = lowest >= near_floor_threshold
    collapse_ratio = height / max(features.baseline_height, 1.0)
    collapsed = collapse_ratio <= cfg.collapse_ratio_threshold
    post_fall_mask = near_floor | collapsed

    rapid_down = vy >= cfg.velocity_threshold_px_s
    min_rapid_frames = max(1, int(cfg.min_rapid_frames))
    min_persistence_frames = max(1, int(cfg.persistence_seconds * fps))
    event_window = max(1, int(cfg.event_window_seconds * fps))
    displacement_threshold = max(cfg.displacement_min_px, cfg.displacement_min_ratio * frame_height)

    best_candidate: Dict[str, float] = {"score": 0.0}

    for rapid_start, rapid_end in consecutive_true_runs(rapid_down):
        rapid_len = rapid_end - rapid_start + 1
        if rapid_len < min_rapid_frames:
            continue

        end_frame = min(len(center) - 1, rapid_start + event_window)
        displacement = float(np.max(center[rapid_start : end_frame + 1]) - center[rapid_start])
        if displacement < displacement_threshold:
            continue

        persist_search_end = min(
            len(post_fall_mask) - 1,
            rapid_start + event_window + (2 * min_persistence_frames),
        )
        post_segment = post_fall_mask[rapid_start : persist_search_end + 1]
        longest_persistence = _longest_true_run(post_segment)
        if longest_persistence < min_persistence_frames:
            continue

        max_vy = float(np.max(vy[rapid_start : rapid_end + 1]))
        persistence = float(longest_persistence)

        velocity_score = min(1.0, max_vy / (cfg.velocity_threshold_px_s * 1.8))
        displacement_score = min(1.0, displacement / (displacement_threshold * 1.8))
        persistence_score = min(1.0, persistence / (min_persistence_frames * 1.5))
        score = (0.4 * velocity_score) + (0.35 * displacement_score) + (0.25 * persistence_score)

        if score > best_candidate["score"]:
            best_candidate = {
                "score": score,
                "event_frame": float(rapid_start),
                "max_vy": max_vy,
                "displacement": displacement,
                "persistence_frames": persistence,
                "floor_y": floor_y,
            }

    if best_candidate["score"] <= 0.0:
        metrics = {
            "max_vy": float(np.max(vy)),
            "floor_y": floor_y,
            "baseline_height": float(features.baseline_height),
        }
        return FallDecision(
            label="no_fall",
            confidence=0.05,
            event_frame=None,
            reason="conditions_not_met",
            metrics=metrics,
        )

    confidence = min(0.99, 0.45 + best_candidate["score"])
    metrics = {
        "max_vy": best_candidate["max_vy"],
        "displacement": best_candidate["displacement"],
        "persistence_frames": best_candidate["persistence_frames"],
        "floor_y": best_candidate["floor_y"],
        "baseline_height": float(features.baseline_height),
    }
    return FallDecision(
        label="fall",
        confidence=float(confidence),
        event_frame=int(best_candidate["event_frame"]),
        reason="rapid_downward_motion_with_ground_persistence",
        metrics=metrics,
    )
