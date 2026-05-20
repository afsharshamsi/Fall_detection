from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
from ultralytics import YOLO

from .classifier import classify_fall
from .config import FallDetectionConfig
from .features import build_track_features
from .models import FallDecision, TrackObservation
from .tracking import collect_tracks_from_video, select_primary_track

COCO_SKELETON_EDGES = [
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


@dataclass
class VideoPrediction:
    video_path: str
    label: str
    confidence: float
    event_frame: Optional[int]
    reason: str
    fps: float
    frame_count: int
    selected_track_length: int
    metrics: Dict[str, float]


def _write_debug_csv(
    output_csv_path: Path,
    frame_indices,
    center_y,
    center_y_smooth,
    lowest_y,
    lowest_y_smooth,
    body_height,
    body_height_smooth,
    v_y,
):
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with output_csv_path.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "frame",
                "center_y",
                "center_y_smooth",
                "lowest_y",
                "lowest_y_smooth",
                "body_height",
                "body_height_smooth",
                "v_y",
            ]
        )
        for idx in range(len(frame_indices)):
            writer.writerow(
                [
                    int(frame_indices[idx]),
                    float(center_y[idx]),
                    float(center_y_smooth[idx]),
                    float(lowest_y[idx]),
                    float(lowest_y_smooth[idx]),
                    float(body_height[idx]),
                    float(body_height_smooth[idx]),
                    float(v_y[idx]),
                ]
            )


def _draw_track_overlay(
    frame,
    split_x: int,
    obs: Optional[TrackObservation],
    keypoint_conf_threshold: float,
):
    if obs is None:
        return

    x1, y1, x2, y2 = [int(v) for v in obs.bbox_xyxy]
    cv2.rectangle(frame, (x1 + split_x, y1), (x2 + split_x, y2), (0, 255, 255), 2)

    for idx, (x, y) in enumerate(obs.keypoints_xy):
        conf = float(obs.keypoints_conf[idx]) if idx < len(obs.keypoints_conf) else 1.0
        if conf < keypoint_conf_threshold:
            continue
        cv2.circle(frame, (int(x) + split_x, int(y)), 3, (0, 255, 0), -1)

    for start_idx, end_idx in COCO_SKELETON_EDGES:
        if start_idx >= len(obs.keypoints_xy) or end_idx >= len(obs.keypoints_xy):
            continue
        start_conf = float(obs.keypoints_conf[start_idx]) if start_idx < len(obs.keypoints_conf) else 1.0
        end_conf = float(obs.keypoints_conf[end_idx]) if end_idx < len(obs.keypoints_conf) else 1.0
        if start_conf < keypoint_conf_threshold or end_conf < keypoint_conf_threshold:
            continue
        x1_l, y1_l = obs.keypoints_xy[start_idx]
        x2_l, y2_l = obs.keypoints_xy[end_idx]
        cv2.line(
            frame,
            (int(x1_l) + split_x, int(y1_l)),
            (int(x2_l) + split_x, int(y2_l)),
            (255, 255, 0),
            2,
        )


def _write_result_video(
    video_path: str,
    output_path: Path,
    main_track: List[TrackObservation],
    decision: FallDecision,
    cfg: FallDetectionConfig,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video for rendering: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 1 or height <= 1:
        cap.release()
        raise RuntimeError(f"Invalid video size for rendering: {video_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open output video writer: {output_path}")

    obs_by_frame = {obs.frame_idx: obs for obs in main_track}
    label_color = (0, 0, 255) if decision.label == "fall" else (0, 180, 0)
    event_frame = decision.event_frame

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        split_x = frame.shape[1] // 2
        obs = obs_by_frame.get(frame_idx)
        _draw_track_overlay(frame, split_x, obs, cfg.keypoint_conf_threshold)

        label_text = f"Prediction: {decision.label} ({decision.confidence:.2f})"
        cv2.putText(frame, label_text, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, label_color, 2, cv2.LINE_AA)

        if decision.label == "fall" and event_frame is not None and frame_idx >= event_frame:
            cv2.putText(frame, "FALL EVENT", (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)

        writer.write(frame)
        frame_idx += 1

    writer.release()
    cap.release()


def predict_video(video_path: str, model: YOLO, cfg: FallDetectionConfig) -> VideoPrediction:
    tracks = collect_tracks_from_video(video_path, model=model, cfg=cfg)
    main_track = select_primary_track(tracks, cfg=cfg)

    features = build_track_features(
        observations=main_track,
        total_frames=tracks.frame_count,
        fps=tracks.fps,
        cfg=cfg,
    )
    decision: FallDecision = classify_fall(
        features=features,
        frame_height=tracks.frame_height,
        fps=tracks.fps,
        cfg=cfg,
    )

    if cfg.save_debug_csv:
        out_dir = cfg.output_dir / Path(video_path).stem
        _write_debug_csv(
            output_csv_path=out_dir / "features.csv",
            frame_indices=features.frame_indices,
            center_y=features.center_y,
            center_y_smooth=features.center_y_smooth,
            lowest_y=features.lowest_y,
            lowest_y_smooth=features.lowest_y_smooth,
            body_height=features.body_height,
            body_height_smooth=features.body_height_smooth,
            v_y=features.v_y,
        )

    if cfg.save_result_video:
        out_dir = cfg.output_dir / Path(video_path).stem
        output_video_path = out_dir / Path(video_path).name
        _write_result_video(
            video_path=video_path,
            output_path=output_video_path,
            main_track=main_track,
            decision=decision,
            cfg=cfg,
        )

    return VideoPrediction(
        video_path=video_path,
        label=decision.label,
        confidence=decision.confidence,
        event_frame=decision.event_frame,
        reason=decision.reason,
        fps=tracks.fps,
        frame_count=tracks.frame_count,
        selected_track_length=len(main_track),
        metrics=decision.metrics,
    )


def predictions_to_dicts(predictions: List[VideoPrediction]) -> List[Dict]:
    rows = []
    for prediction in predictions:
        row = asdict(prediction)
        metrics = row.pop("metrics", {})
        for key, value in metrics.items():
            row[f"metric_{key}"] = value
        rows.append(row)
    return rows
