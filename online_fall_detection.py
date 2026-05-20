from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Union

import cv2
import numpy as np
from ultralytics import YOLO

from fall_detector import FallDetectionConfig
from fall_detector.models import TrackObservation


TORSO_POINTS = [5, 6, 11, 12]  # shoulders + hips
LOWER_BODY_POINTS = [11, 12, 13, 14, 15, 16]  # hips, knees, ankles

CaptureValue = Union[int, str]


EVENT_FIELDS = [
    "source",
    "source_name",
    "track_id",
    "event_frame",
    "detection_frame",
    "event_time_s",
    "detection_time_s",
    "latency_s",
    "detection_delay_s",
    "confidence",
    "reason",
    "max_vy",
    "displacement",
    "persistence_frames",
    "center_y_ratio",
    "lowest_y_ratio",
    "floor_y",
    "baseline_height",
]

SUMMARY_FIELDS = [
    "source",
    "source_name",
    "label",
    "fall_detected",
    "event_frame",
    "detection_frame",
    "event_time_s",
    "detection_time_s",
    "latency_s",
    "latency_max_s",
    "realtime_lag_s",
    "realtime_lag_max_s",
    "processing_fps",
    "detection_delay_s",
    "track_id",
    "confidence",
    "reason",
    "fps",
    "frames_processed",
]


@dataclass
class CaptureSource:
    capture_value: CaptureValue
    source: str
    source_name: str


@dataclass
class OnlineFallCandidate:
    event_frame: int
    start_center_y: float
    event_window_end_frame: int
    search_end_frame: int
    rapid_frames: int
    max_vy: float
    max_displacement: float = 0.0
    current_persistence: int = 0
    longest_persistence: int = 0


@dataclass
class OnlineFallEvent:
    track_id: int
    event_frame: int
    detection_frame: int
    confidence: float
    reason: str
    metrics: Dict[str, float]


class CsvAppender:
    def __init__(self, output_path: Path, fieldnames: List[str]):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = output_path.open("w", newline="")
        self._writer = csv.DictWriter(self._fp, fieldnames=fieldnames, extrasaction="ignore")
        self._writer.writeheader()
        self._fp.flush()

    def write(self, row: Dict):
        self._writer.writerow(row)
        self._fp.flush()

    def close(self):
        self._fp.close()


@dataclass
class RuntimeStats:
    started_at: float
    frame_count: int = 0
    latency_sum_s: float = 0.0
    latency_max_s: float = 0.0
    realtime_lag_sum_s: float = 0.0
    realtime_lag_max_s: float = 0.0

    def record(self, frame_idx: int, fps: float, process_started_at: float, process_finished_at: float) -> float:
        latency_s = max(0.0, process_finished_at - process_started_at)
        elapsed_s = max(0.0, process_finished_at - self.started_at)
        expected_frame_time_s = float(frame_idx) / max(float(fps), 1e-6)
        realtime_lag_s = max(0.0, elapsed_s - expected_frame_time_s)

        self.frame_count += 1
        self.latency_sum_s += latency_s
        self.latency_max_s = max(self.latency_max_s, latency_s)
        self.realtime_lag_sum_s += realtime_lag_s
        self.realtime_lag_max_s = max(self.realtime_lag_max_s, realtime_lag_s)
        return latency_s

    @property
    def latency_avg_s(self) -> float:
        if self.frame_count <= 0:
            return 0.0
        return self.latency_sum_s / self.frame_count

    @property
    def realtime_lag_avg_s(self) -> float:
        if self.frame_count <= 0:
            return 0.0
        return self.realtime_lag_sum_s / self.frame_count

    @property
    def processing_fps(self) -> float:
        elapsed_s = max(0.0, time.perf_counter() - self.started_at)
        if elapsed_s <= 0.0:
            return 0.0
        return self.frame_count / elapsed_s


def _list_videos(videos_dir: Path) -> List[Path]:
    if not videos_dir.exists():
        raise FileNotFoundError(f"Videos directory not found: {videos_dir}")
    video_exts = {".mp4", ".mov", ".avi", ".mkv"}
    return sorted([p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in video_exts])


def _parse_capture_source(source: str) -> CaptureSource:
    if source.isdigit():
        return CaptureSource(capture_value=int(source), source=source, source_name=f"camera_{source}")

    path = Path(source)
    source_name = path.name if path.name else source
    return CaptureSource(capture_value=source, source=source, source_name=source_name)


def _sources_from_args(args) -> List[CaptureSource]:
    if args.source is not None:
        source_path = Path(args.source)
        if source_path.exists() and source_path.is_dir():
            videos = _list_videos(source_path)
            if not videos:
                raise RuntimeError(f"No videos found in {source_path}")
            return [
                CaptureSource(capture_value=str(video), source=str(video), source_name=video.name)
                for video in videos
            ]
        return [_parse_capture_source(args.source)]

    videos = _list_videos(Path(args.videos_dir))
    if not videos:
        raise RuntimeError(f"No videos found in {args.videos_dir}")
    return [
        CaptureSource(capture_value=str(video), source=str(video), source_name=video.name)
        for video in videos
    ]


def _tensor_to_numpy(value) -> np.ndarray:
    if value is None:
        return np.array([])
    return value.detach().cpu().numpy()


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


def _finite_mean(values: Iterable[float]) -> float:
    finite = [float(v) for v in values if np.isfinite(v)]
    if not finite:
        return float("nan")
    return float(np.mean(finite))


def _finite_median(values: Iterable[float], default: float = 1.0) -> float:
    finite = [float(v) for v in values if np.isfinite(v) and float(v) > 0.0]
    if not finite:
        return float(default)
    return float(np.median(finite))


def _round_or_none(value: Optional[float], digits: int = 3):
    if value is None:
        return None
    return round(float(value), digits)


def _frame_time(frame_idx: Optional[int], fps: float) -> Optional[float]:
    if frame_idx is None:
        return None
    return float(frame_idx) / max(float(fps), 1e-6)


def _event_to_row(event: OnlineFallEvent, source: CaptureSource, fps: float, latency_s: float) -> Dict:
    event_time = _frame_time(event.event_frame, fps)
    detection_time = _frame_time(event.detection_frame, fps)
    detection_delay = None
    if event_time is not None and detection_time is not None:
        detection_delay = max(0.0, detection_time - event_time)

    return {
        "source": source.source,
        "source_name": source.source_name,
        "track_id": event.track_id,
        "event_frame": event.event_frame,
        "detection_frame": event.detection_frame,
        "event_time_s": _round_or_none(event_time),
        "detection_time_s": _round_or_none(detection_time),
        "latency_s": round(float(latency_s), 3),
        "detection_delay_s": _round_or_none(detection_delay),
        "confidence": round(event.confidence, 3),
        "reason": event.reason,
        "max_vy": round(event.metrics.get("max_vy", 0.0), 3),
        "displacement": round(event.metrics.get("displacement", 0.0), 3),
        "persistence_frames": int(event.metrics.get("persistence_frames", 0)),
        "center_y_ratio": round(event.metrics.get("center_y_ratio", 0.0), 3),
        "lowest_y_ratio": round(event.metrics.get("lowest_y_ratio", 0.0), 3),
        "floor_y": round(event.metrics.get("floor_y", 0.0), 3),
        "baseline_height": round(event.metrics.get("baseline_height", 0.0), 3),
    }


def _summary_row(
    source: CaptureSource,
    events: List[OnlineFallEvent],
    fps: float,
    frames_processed: int,
    runtime_stats: RuntimeStats,
) -> Dict:
    first_event = events[0] if events else None
    latency_s = round(runtime_stats.latency_avg_s, 3)
    latency_max_s = round(runtime_stats.latency_max_s, 3)
    realtime_lag_s = round(runtime_stats.realtime_lag_avg_s, 3)
    realtime_lag_max_s = round(runtime_stats.realtime_lag_max_s, 3)
    processing_fps = round(runtime_stats.processing_fps, 3)

    if first_event is None:
        return {
            "source": source.source,
            "source_name": source.source_name,
            "label": "no_fall",
            "fall_detected": False,
            "event_frame": None,
            "detection_frame": None,
            "event_time_s": None,
            "detection_time_s": None,
            "latency_s": latency_s,
            "latency_max_s": latency_max_s,
            "realtime_lag_s": realtime_lag_s,
            "realtime_lag_max_s": realtime_lag_max_s,
            "processing_fps": processing_fps,
            "detection_delay_s": 0.0,
            "track_id": None,
            "confidence": 0.0,
            "reason": "no_online_fall_event",
            "fps": round(float(fps), 3),
            "frames_processed": frames_processed,
        }

    event_time = _frame_time(first_event.event_frame, fps)
    detection_time = _frame_time(first_event.detection_frame, fps)
    detection_delay = 0.0
    if event_time is not None and detection_time is not None:
        detection_delay = max(0.0, detection_time - event_time)

    return {
        "source": source.source,
        "source_name": source.source_name,
        "label": "fall",
        "fall_detected": True,
        "event_frame": first_event.event_frame,
        "detection_frame": first_event.detection_frame,
        "event_time_s": _round_or_none(event_time),
        "detection_time_s": _round_or_none(detection_time),
        "latency_s": latency_s,
        "latency_max_s": latency_max_s,
        "realtime_lag_s": realtime_lag_s,
        "realtime_lag_max_s": realtime_lag_max_s,
        "processing_fps": processing_fps,
        "detection_delay_s": round(detection_delay, 3),
        "track_id": first_event.track_id,
        "confidence": round(first_event.confidence, 3),
        "reason": first_event.reason,
        "fps": round(float(fps), 3),
        "frames_processed": frames_processed,
    }


class OnlineTrackState:
    def __init__(
        self,
        track_id: int,
        fps: float,
        frame_height: int,
        cfg: FallDetectionConfig,
        floor_window_seconds: float,
        max_gap_frames: int,
        startup_window_seconds: float,
        startup_persistence_seconds: float,
        startup_center_y_ratio: float,
        startup_lowest_y_ratio: float,
    ):
        self.track_id = track_id
        self.fps = float(fps)
        self.frame_height = int(frame_height)
        self.cfg = cfg
        self.max_gap_frames = max(1, int(max_gap_frames))
        self.startup_window_frames = max(1, int(startup_window_seconds * self.fps))
        self.startup_persistence_frames = max(1, int(startup_persistence_seconds * self.fps))
        self.startup_center_y_ratio = float(startup_center_y_ratio)
        self.startup_lowest_y_ratio = float(startup_lowest_y_ratio)

        smooth_window = max(1, int(cfg.smooth_window))
        floor_window_frames = max(30, int(floor_window_seconds * self.fps))

        self.center_window: Deque[float] = deque(maxlen=smooth_window)
        self.lowest_window: Deque[float] = deque(maxlen=smooth_window)
        self.height_window: Deque[float] = deque(maxlen=smooth_window)
        self.floor_values: Deque[float] = deque(maxlen=floor_window_frames)
        self.baseline_values: List[float] = []
        self.baseline_frames = max(1, int(cfg.baseline_seconds * self.fps))

        self.last_center_y: Optional[float] = None
        self.last_lowest_y: Optional[float] = None
        self.last_body_height: Optional[float] = None
        self.last_smooth_center_y: Optional[float] = None
        self.last_lowest_smooth: Optional[float] = None
        self.last_height_smooth: Optional[float] = None
        self.last_floor_y: Optional[float] = None
        self.last_baseline_height: Optional[float] = None
        self.last_post_fall = False
        self.last_frame_idx: Optional[int] = None
        self.last_seen_frame: Optional[int] = None
        self.track_start_frame: Optional[int] = None

        self.rapid_run_len = 0
        self.rapid_start_frame: Optional[int] = None
        self.rapid_start_center_y: Optional[float] = None
        self.rapid_max_vy = 0.0
        self.candidate: Optional[OnlineFallCandidate] = None
        self.startup_low_posture_frames = 0
        self.confirmed = False

    def is_stale(self, frame_idx: int) -> bool:
        if self.last_seen_frame is None:
            return False
        return frame_idx - self.last_seen_frame > self.max_gap_frames

    def update_missing(self, frame_idx: int) -> Optional[OnlineFallEvent]:
        if self.confirmed or self.candidate is None or self.last_seen_frame is None:
            return None
        if frame_idx - self.last_seen_frame > self.max_gap_frames:
            return None
        if self.last_smooth_center_y is None:
            return None

        return self._update_candidate(
            frame_idx=frame_idx,
            center_smooth=self.last_smooth_center_y,
            vy=0.0,
            post_fall=self.last_post_fall,
            floor_y=self.last_floor_y if self.last_floor_y is not None else 0.0,
            baseline_height=self.last_baseline_height if self.last_baseline_height is not None else 1.0,
        )

    def update(self, obs: TrackObservation) -> Optional[OnlineFallEvent]:
        if self.confirmed:
            self.last_seen_frame = obs.frame_idx
            return None

        if self.last_frame_idx is not None and obs.frame_idx - self.last_frame_idx > self.max_gap_frames:
            self._reset_motion_state()
        if self.track_start_frame is None:
            self.track_start_frame = obs.frame_idx

        center_y = _mean_y(obs.keypoints_xy, obs.keypoints_conf, TORSO_POINTS, self.cfg.keypoint_conf_threshold)
        lowest_y = _max_y(obs.keypoints_xy, obs.keypoints_conf, LOWER_BODY_POINTS, self.cfg.keypoint_conf_threshold)
        body_height = _body_height(obs.keypoints_xy, obs.keypoints_conf, self.cfg.keypoint_conf_threshold)

        center_y = self._fill_missing(center_y, self.last_center_y)
        lowest_y = self._fill_missing(lowest_y, self.last_lowest_y)
        body_height = self._fill_missing(body_height, self.last_body_height)

        if not np.isfinite(center_y):
            self.last_seen_frame = obs.frame_idx
            return None

        self.center_window.append(center_y)
        self.lowest_window.append(lowest_y)
        self.height_window.append(body_height)

        center_smooth = _finite_mean(self.center_window)
        lowest_smooth = _finite_mean(self.lowest_window)
        height_smooth = _finite_mean(self.height_window)
        if not np.isfinite(center_smooth):
            self.last_seen_frame = obs.frame_idx
            return None

        if np.isfinite(lowest_smooth):
            self.floor_values.append(lowest_smooth)
        if len(self.baseline_values) < self.baseline_frames and np.isfinite(height_smooth) and height_smooth > 0.0:
            self.baseline_values.append(height_smooth)

        vy = 0.0
        if self.last_smooth_center_y is not None and self.last_frame_idx is not None:
            frame_delta = max(1, obs.frame_idx - self.last_frame_idx)
            vy_smooth = (center_smooth - self.last_smooth_center_y) * self.fps / frame_delta
            vy_raw = 0.0
            if self.last_center_y is not None and np.isfinite(self.last_center_y):
                vy_raw = (center_y - self.last_center_y) * self.fps / frame_delta
            vy = max(vy_smooth, vy_raw)

        floor_y = self._floor_y(lowest_smooth)
        baseline_height = self._baseline_height(height_smooth)
        post_fall = self._post_fall(lowest_smooth, height_smooth, floor_y, baseline_height)
        self.last_lowest_smooth = lowest_smooth if np.isfinite(lowest_smooth) else self.last_lowest_smooth
        self.last_height_smooth = height_smooth if np.isfinite(height_smooth) else self.last_height_smooth
        self.last_floor_y = floor_y
        self.last_baseline_height = baseline_height
        self.last_post_fall = post_fall

        event = self._update_startup_fall_check(
            frame_idx=obs.frame_idx,
            center_smooth=center_smooth,
            lowest_smooth=lowest_smooth,
            floor_y=floor_y,
            baseline_height=baseline_height,
        )
        if event is not None:
            self.last_center_y = center_y if np.isfinite(center_y) else self.last_center_y
            self.last_lowest_y = lowest_y if np.isfinite(lowest_y) else self.last_lowest_y
            self.last_body_height = body_height if np.isfinite(body_height) else self.last_body_height
            self.last_smooth_center_y = center_smooth
            self.last_frame_idx = obs.frame_idx
            self.last_seen_frame = obs.frame_idx
            return event

        event = self._update_candidate(
            frame_idx=obs.frame_idx,
            center_smooth=center_smooth,
            vy=vy,
            post_fall=post_fall,
            floor_y=floor_y,
            baseline_height=baseline_height,
        )

        self.last_center_y = center_y if np.isfinite(center_y) else self.last_center_y
        self.last_lowest_y = lowest_y if np.isfinite(lowest_y) else self.last_lowest_y
        self.last_body_height = body_height if np.isfinite(body_height) else self.last_body_height
        self.last_smooth_center_y = center_smooth
        self.last_frame_idx = obs.frame_idx
        self.last_seen_frame = obs.frame_idx
        return event

    def _update_startup_fall_check(
        self,
        frame_idx: int,
        center_smooth: float,
        lowest_smooth: float,
        floor_y: float,
        baseline_height: float,
    ) -> Optional[OnlineFallEvent]:
        if self.track_start_frame is None:
            return None
        if frame_idx - self.track_start_frame > self.startup_window_frames:
            return None
        if not np.isfinite(center_smooth) or not np.isfinite(lowest_smooth):
            self.startup_low_posture_frames = 0
            return None

        center_ratio = float(center_smooth) / max(float(self.frame_height), 1.0)
        lowest_ratio = float(lowest_smooth) / max(float(self.frame_height), 1.0)
        low_posture = (
            center_ratio >= self.startup_center_y_ratio
            and lowest_ratio >= self.startup_lowest_y_ratio
        )
        if low_posture:
            self.startup_low_posture_frames += 1
        else:
            self.startup_low_posture_frames = 0

        if self.startup_low_posture_frames < self.startup_persistence_frames:
            return None

        center_score = min(1.0, center_ratio / max(self.startup_center_y_ratio * 1.2, 1e-6))
        lowest_score = min(1.0, lowest_ratio / max(self.startup_lowest_y_ratio * 1.1, 1e-6))
        persistence_score = min(1.0, self.startup_low_posture_frames / (self.startup_persistence_frames * 1.5))
        confidence = min(0.95, 0.45 + (0.25 * center_score) + (0.2 * lowest_score) + (0.1 * persistence_score))

        self.confirmed = True
        return OnlineFallEvent(
            track_id=self.track_id,
            event_frame=self.track_start_frame,
            detection_frame=frame_idx,
            confidence=float(confidence),
            reason="online_startup_persistent_low_posture",
            metrics={
                "max_vy": 0.0,
                "displacement": 0.0,
                "persistence_frames": float(self.startup_low_posture_frames),
                "center_y_ratio": center_ratio,
                "lowest_y_ratio": lowest_ratio,
                "floor_y": float(floor_y),
                "baseline_height": float(baseline_height),
            },
        )

    def _update_candidate(
        self,
        frame_idx: int,
        center_smooth: float,
        vy: float,
        post_fall: bool,
        floor_y: float,
        baseline_height: float,
    ) -> Optional[OnlineFallEvent]:
        min_rapid_frames = max(1, int(self.cfg.min_rapid_frames))
        min_persistence_frames = max(1, int(self.cfg.persistence_seconds * self.fps))
        event_window_frames = max(1, int(self.cfg.event_window_seconds * self.fps))
        displacement_threshold = max(
            self.cfg.displacement_min_px,
            self.cfg.displacement_min_ratio * self.frame_height,
        )

        rapid_down = vy >= self.cfg.velocity_threshold_px_s
        if rapid_down:
            if self.rapid_run_len == 0:
                self.rapid_start_frame = frame_idx
                self.rapid_start_center_y = center_smooth
                self.rapid_max_vy = float(vy)
            self.rapid_run_len += 1
            self.rapid_max_vy = max(self.rapid_max_vy, float(vy))

            if self.rapid_run_len >= min_rapid_frames and self.candidate is None:
                event_frame = int(self.rapid_start_frame if self.rapid_start_frame is not None else frame_idx)
                start_center = float(self.rapid_start_center_y if self.rapid_start_center_y is not None else center_smooth)
                self.candidate = OnlineFallCandidate(
                    event_frame=event_frame,
                    start_center_y=start_center,
                    event_window_end_frame=event_frame + event_window_frames,
                    search_end_frame=event_frame + event_window_frames + (2 * min_persistence_frames),
                    rapid_frames=self.rapid_run_len,
                    max_vy=self.rapid_max_vy,
                )
        else:
            self.rapid_run_len = 0
            self.rapid_start_frame = None
            self.rapid_start_center_y = None
            self.rapid_max_vy = 0.0

        if self.candidate is None:
            return None

        candidate = self.candidate
        if frame_idx <= candidate.event_window_end_frame:
            candidate.max_displacement = max(
                candidate.max_displacement,
                float(center_smooth - candidate.start_center_y),
            )

        candidate.max_vy = max(candidate.max_vy, float(vy))
        candidate.rapid_frames = max(candidate.rapid_frames, self.rapid_run_len)

        if post_fall:
            candidate.current_persistence += 1
        else:
            candidate.current_persistence = 0
        candidate.longest_persistence = max(candidate.longest_persistence, candidate.current_persistence)

        if (
            candidate.rapid_frames >= min_rapid_frames
            and candidate.max_displacement >= displacement_threshold
            and candidate.longest_persistence >= min_persistence_frames
        ):
            velocity_score = min(1.0, candidate.max_vy / (self.cfg.velocity_threshold_px_s * 1.8))
            displacement_score = min(1.0, candidate.max_displacement / (displacement_threshold * 1.8))
            persistence_score = min(1.0, candidate.longest_persistence / (min_persistence_frames * 1.5))
            score = (0.4 * velocity_score) + (0.35 * displacement_score) + (0.25 * persistence_score)
            confidence = min(0.99, 0.45 + score)

            self.confirmed = True
            return OnlineFallEvent(
                track_id=self.track_id,
                event_frame=candidate.event_frame,
                detection_frame=frame_idx,
                confidence=float(confidence),
                reason="online_rapid_downward_motion_with_ground_persistence",
                metrics={
                    "max_vy": float(candidate.max_vy),
                    "displacement": float(candidate.max_displacement),
                    "persistence_frames": float(candidate.longest_persistence),
                    "center_y_ratio": float(center_smooth) / max(float(self.frame_height), 1.0),
                    "lowest_y_ratio": (
                        float(self.last_lowest_smooth) / max(float(self.frame_height), 1.0)
                        if self.last_lowest_smooth is not None
                        else 0.0
                    ),
                    "floor_y": float(floor_y),
                    "baseline_height": float(baseline_height),
                },
            )

        if frame_idx > candidate.search_end_frame:
            self.candidate = None

        return None

    def _post_fall(self, lowest_smooth: float, height_smooth: float, floor_y: float, baseline_height: float) -> bool:
        near_floor = False
        if np.isfinite(lowest_smooth) and np.isfinite(floor_y):
            near_floor_threshold = floor_y - (self.cfg.near_floor_margin_ratio * self.frame_height)
            near_floor = lowest_smooth >= near_floor_threshold

        collapsed = False
        if np.isfinite(height_smooth) and baseline_height > 0.0:
            collapsed = (height_smooth / baseline_height) <= self.cfg.collapse_ratio_threshold

        return near_floor or collapsed

    def _floor_y(self, fallback: float) -> float:
        finite = [float(v) for v in self.floor_values if np.isfinite(v)]
        if not finite:
            return float(fallback) if np.isfinite(fallback) else 0.0
        return float(np.percentile(finite, self.cfg.floor_percentile))

    def _baseline_height(self, fallback: float) -> float:
        return _finite_median(self.baseline_values, default=fallback if np.isfinite(fallback) else 1.0)

    @staticmethod
    def _fill_missing(value: float, previous: Optional[float]) -> float:
        if np.isfinite(value):
            return float(value)
        if previous is not None and np.isfinite(previous):
            return float(previous)
        return float("nan")

    def _reset_motion_state(self):
        self.rapid_run_len = 0
        self.rapid_start_frame = None
        self.rapid_start_center_y = None
        self.rapid_max_vy = 0.0
        self.candidate = None


def _select_frame_region(frame: np.ndarray, input_region: str) -> np.ndarray:
    if input_region == "full":
        return frame

    split_x = frame.shape[1] // 2
    if input_region == "left":
        return frame[:, :split_x]
    return frame[:, split_x:]


def _observations_from_result(
    result,
    frame_idx: int,
    frame_width: int,
    frame_height: int,
    cfg: FallDetectionConfig,
) -> List[TrackObservation]:
    if result.boxes is None or result.keypoints is None or result.boxes.id is None:
        return []

    boxes_xyxy = _tensor_to_numpy(result.boxes.xyxy)
    boxes_conf = _tensor_to_numpy(result.boxes.conf)
    track_ids = _tensor_to_numpy(result.boxes.id).astype(int)
    keypoints_xy = _tensor_to_numpy(result.keypoints.xy)
    keypoints_conf = _tensor_to_numpy(result.keypoints.conf)

    observations = []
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
            frame_width=frame_width,
            frame_height=frame_height,
        )

        if obs.bbox_area_ratio < cfg.min_bbox_area_ratio:
            continue
        observations.append(obs)

    return observations


def process_source_online(
    source: CaptureSource,
    model: YOLO,
    cfg: FallDetectionConfig,
    event_writer: CsvAppender,
    input_region: str,
    floor_window_seconds: float,
    max_track_gap_seconds: float,
    refractory_seconds: float,
    startup_window_seconds: float,
    startup_persistence_seconds: float,
    startup_center_y_ratio: float,
    startup_lowest_y_ratio: float,
    max_frames: Optional[int],
    stop_after_first_fall: bool,
) -> Dict:
    cap = cv2.VideoCapture(source.capture_value)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open source: {source.source}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.0:
        fps = 30.0

    states: Dict[int, OnlineTrackState] = {}
    events: List[OnlineFallEvent] = []
    frame_idx = 0
    last_accepted_detection_frame: Optional[int] = None
    refractory_frames = max(1, int(refractory_seconds * fps))
    max_gap_frames = max(1, int(max_track_gap_seconds * fps))
    runtime_stats = RuntimeStats(started_at=time.perf_counter())

    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break

            ok, frame = cap.read()
            if not ok:
                break
            process_started_at = time.perf_counter()

            rgb_frame = _select_frame_region(frame, input_region)
            frame_height, frame_width = rgb_frame.shape[:2]
            results = model.track(
                source=rgb_frame,
                persist=frame_idx > 0,
                verbose=False,
                conf=cfg.det_conf,
                iou=cfg.det_iou,
                tracker=cfg.tracker_cfg,
            )

            observations: List[TrackObservation] = []
            if results:
                observations = _observations_from_result(
                    result=results[0],
                    frame_idx=frame_idx,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    cfg=cfg,
                )

            seen_track_ids = {obs.track_id for obs in observations}
            accepted_events_this_frame: List[OnlineFallEvent] = []
            stop_requested = False

            def accept_event(event: OnlineFallEvent) -> bool:
                nonlocal last_accepted_detection_frame
                if (
                    last_accepted_detection_frame is not None
                    and event.detection_frame - last_accepted_detection_frame <= refractory_frames
                ):
                    return False

                events.append(event)
                accepted_events_this_frame.append(event)
                last_accepted_detection_frame = event.detection_frame
                return True

            for obs in observations:
                state = states.get(obs.track_id)
                if state is None:
                    state = OnlineTrackState(
                        track_id=obs.track_id,
                        fps=fps,
                        frame_height=frame_height,
                        cfg=cfg,
                        floor_window_seconds=floor_window_seconds,
                        max_gap_frames=max_gap_frames,
                        startup_window_seconds=startup_window_seconds,
                        startup_persistence_seconds=startup_persistence_seconds,
                        startup_center_y_ratio=startup_center_y_ratio,
                        startup_lowest_y_ratio=startup_lowest_y_ratio,
                    )
                    states[obs.track_id] = state

                event = state.update(obs)
                if event is None:
                    continue

                if accept_event(event) and stop_after_first_fall:
                    stop_requested = True
                    break

            if not stop_requested:
                for track_id, state in list(states.items()):
                    if track_id in seen_track_ids:
                        continue
                    event = state.update_missing(frame_idx)
                    if event is None:
                        continue
                    if accept_event(event) and stop_after_first_fall:
                        stop_requested = True
                        break

            stale_track_ids = [track_id for track_id, state in states.items() if state.is_stale(frame_idx)]
            for track_id in stale_track_ids:
                del states[track_id]

            process_finished_at = time.perf_counter()
            frame_latency_s = runtime_stats.record(
                frame_idx=frame_idx,
                fps=fps,
                process_started_at=process_started_at,
                process_finished_at=process_finished_at,
            )
            for event in accepted_events_this_frame:
                event_writer.write(_event_to_row(event, source, fps, latency_s=frame_latency_s))

            frame_idx += 1
            if stop_requested:
                return _summary_row(source, events, fps, frame_idx, runtime_stats)
    finally:
        cap.release()

    return _summary_row(source, events, fps, frame_idx, runtime_stats)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Online fall detection using YOLO pose tracking and causal postprocessing."
    )
    parser.add_argument("--model-path", default="yolo11n-pose.pt")
    parser.add_argument("--source", default=None, help="Video path, directory, stream URL, or camera index such as 0.")
    parser.add_argument("--videos-dir", default="videos", help="Used when --source is not provided.")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--events-csv", default=None, help="Fall-only event CSV path.")
    parser.add_argument("--summary-csv", default=None, help="Per-source summary CSV path.")
    parser.add_argument("--input-region", choices=["right", "left", "full"], default="right")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--stop-after-first-fall", action="store_true")

    parser.add_argument("--floor-window-seconds", type=float, default=30.0)
    parser.add_argument("--max-track-gap-seconds", type=float, default=2.0)
    parser.add_argument("--refractory-seconds", type=float, default=3.0)
    parser.add_argument("--startup-window-seconds", type=float, default=2.0)
    parser.add_argument("--startup-persistence-seconds", type=float, default=0.2)
    parser.add_argument("--startup-center-y-ratio", type=float, default=0.50)
    parser.add_argument("--startup-lowest-y-ratio", type=float, default=0.74)

    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--det-iou", type=float, default=0.5)
    parser.add_argument("--min-visible-keypoints", type=int, default=5)
    parser.add_argument("--keypoint-conf-threshold", type=float, default=0.35)
    parser.add_argument("--min-track-frames", type=int, default=12)
    parser.add_argument("--velocity-threshold", type=float, default=140.0)
    parser.add_argument("--min-rapid-frames", type=int, default=2)
    parser.add_argument("--persistence-seconds", type=float, default=0.2)
    parser.add_argument("--displacement-min-ratio", type=float, default=0.12)
    parser.add_argument("--displacement-min-px", type=float, default=25.0)
    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    events_csv = Path(args.events_csv) if args.events_csv else output_dir / "online_fall_events.csv"
    summary_csv = Path(args.summary_csv) if args.summary_csv else output_dir / "online_fall_summary.csv"

    cfg = FallDetectionConfig(
        model_path=Path(args.model_path),
        det_conf=args.det_conf,
        det_iou=args.det_iou,
        min_visible_keypoints=args.min_visible_keypoints,
        keypoint_conf_threshold=args.keypoint_conf_threshold,
        min_track_frames=args.min_track_frames,
        velocity_threshold_px_s=args.velocity_threshold,
        min_rapid_frames=args.min_rapid_frames,
        persistence_seconds=args.persistence_seconds,
        displacement_min_ratio=args.displacement_min_ratio,
        displacement_min_px=args.displacement_min_px,
        save_debug_csv=False,
        save_result_video=False,
        output_dir=output_dir,
    )

    sources = _sources_from_args(args)
    model = YOLO(str(cfg.model_path))

    event_writer = CsvAppender(events_csv, EVENT_FIELDS)
    summary_writer = CsvAppender(summary_csv, SUMMARY_FIELDS)
    try:
        for source in sources:
            summary = process_source_online(
                source=source,
                model=model,
                cfg=cfg,
                event_writer=event_writer,
                input_region=args.input_region,
                floor_window_seconds=args.floor_window_seconds,
                max_track_gap_seconds=args.max_track_gap_seconds,
                refractory_seconds=args.refractory_seconds,
                startup_window_seconds=args.startup_window_seconds,
                startup_persistence_seconds=args.startup_persistence_seconds,
                startup_center_y_ratio=args.startup_center_y_ratio,
                startup_lowest_y_ratio=args.startup_lowest_y_ratio,
                max_frames=args.max_frames,
                stop_after_first_fall=args.stop_after_first_fall,
            )
            summary_writer.write(summary)
            print(
                f"{source.source_name}: label={summary['label']}, "
                f"event_frame={summary['event_frame']}, "
                f"detection_frame={summary['detection_frame']}, "
                f"latency_s={summary['latency_s']}"
            )
    finally:
        event_writer.close()
        summary_writer.close()

    print(f"Wrote fall events to {events_csv}")
    print(f"Wrote online summary to {summary_csv}")


if __name__ == "__main__":
    main()
