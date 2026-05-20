from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import cv2
import numpy as np

from .config import FallDetectionConfig
from .models import TrackObservation, VideoTracks


def _tensor_to_numpy(value) -> np.ndarray:
    if value is None:
        return np.array([])
    return value.detach().cpu().numpy()


def collect_tracks_from_video(video_path: str, model, cfg: FallDetectionConfig) -> VideoTracks:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if src_width <= 1 or src_height <= 1:
        cap.release()
        raise RuntimeError(f"Invalid video frame size for {video_path}: {src_width}x{src_height}")

    rgb_width = src_width - (src_width // 2)
    rgb_height = src_height

    tracks: Dict[int, List[TrackObservation]] = defaultdict(list)
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        split_x = frame.shape[1] // 2
        rgb_frame = frame[:, split_x:]

        results = model.track(
            source=rgb_frame,
            persist=True,
            verbose=False,
            conf=cfg.det_conf,
            iou=cfg.det_iou,
            tracker=cfg.tracker_cfg,
        )

        if not results:
            frame_idx += 1
            continue

        result = results[0]
        if result.boxes is None or result.keypoints is None or result.boxes.id is None:
            frame_idx += 1
            continue

        boxes_xyxy = _tensor_to_numpy(result.boxes.xyxy)
        boxes_conf = _tensor_to_numpy(result.boxes.conf)
        track_ids = _tensor_to_numpy(result.boxes.id).astype(int)
        keypoints_xy = _tensor_to_numpy(result.keypoints.xy)
        keypoints_conf = _tensor_to_numpy(result.keypoints.conf)

        for i in range(len(track_ids)):
            kp_conf = keypoints_conf[i] if keypoints_conf.size else np.ones(keypoints_xy.shape[1], dtype=float)
            visible_count = int((kp_conf >= cfg.keypoint_conf_threshold).sum())
            if visible_count < cfg.min_visible_keypoints:
                continue

            obs = TrackObservation(
                frame_idx=frame_idx,
                track_id=int(track_ids[i]),
                bbox_xyxy=boxes_xyxy[i].astype(float),
                bbox_conf=float(boxes_conf[i]) if boxes_conf.size else 0.0,
                keypoints_xy=keypoints_xy[i].astype(float),
                keypoints_conf=kp_conf.astype(float),
                frame_width=rgb_width,
                frame_height=rgb_height,
            )

            if obs.bbox_area_ratio < cfg.min_bbox_area_ratio:
                continue

            tracks[obs.track_id].append(obs)

        frame_idx += 1

    cap.release()
    return VideoTracks(
        video_path=video_path,
        fps=float(fps),
        frame_count=max(frame_count, frame_idx),
        frame_width=rgb_width,
        frame_height=rgb_height,
        tracks=dict(tracks),
    )


def select_primary_track(video_tracks: VideoTracks, cfg: FallDetectionConfig) -> List[TrackObservation]:
    best_track = None
    best_score = -1.0

    for track_id, observations in video_tracks.tracks.items():
        if len(observations) < cfg.min_track_frames:
            continue

        mean_kp_conf = float(
            np.mean([float(np.mean(obs.keypoints_conf)) for obs in observations])
        )
        mean_bbox_area_ratio = float(np.mean([obs.bbox_area_ratio for obs in observations]))
        score = len(observations) + (20.0 * mean_kp_conf) + (300.0 * mean_bbox_area_ratio)

        if score > best_score:
            best_score = score
            best_track = observations

    if best_track is None:
        raise RuntimeError(
            f"No stable track found for {video_tracks.video_path}. "
            "Try lowering min_track_frames/min_visible_keypoints."
        )

    best_track.sort(key=lambda item: item.frame_idx)
    return best_track
