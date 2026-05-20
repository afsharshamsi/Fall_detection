from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
from ultralytics import YOLO

from fall_detector import FallDetectionConfig
from online_fall_detection import (
    EVENT_FIELDS,
    SUMMARY_FIELDS,
    CaptureSource,
    CsvAppender,
    OnlineFallEvent,
    OnlineTrackState,
    RuntimeStats,
    _event_to_row,
    _observations_from_result,
    _select_frame_region,
    _sources_from_args,
    _summary_row,
)


LOCALIZED_EVENT_FIELDS = EVENT_FIELDS + [
    "inference_stride",
    "frames_inferred",
]

LOCALIZED_SUMMARY_FIELDS = SUMMARY_FIELDS + [
    "inference_stride",
    "frames_inferred",
    "frames_skipped",
    "inference_ratio",
]


class LocalizedTrackState(OnlineTrackState):
    def update_skipped(self, frame_idx: int) -> Optional[OnlineFallEvent]:
        event = self.update_missing(frame_idx)
        if event is not None:
            return event

        if self.confirmed or self.track_start_frame is None:
            return None
        if frame_idx - self.track_start_frame > self.startup_window_frames:
            return None
        if self.last_seen_frame is None or frame_idx - self.last_seen_frame > self.max_gap_frames:
            return None
        if self.last_smooth_center_y is None or self.last_lowest_smooth is None:
            return None

        return self._update_startup_fall_check(
            frame_idx=frame_idx,
            center_smooth=self.last_smooth_center_y,
            lowest_smooth=self.last_lowest_smooth,
            floor_y=self.last_floor_y if self.last_floor_y is not None else 0.0,
            baseline_height=self.last_baseline_height if self.last_baseline_height is not None else 1.0,
        )


def _with_localized_metrics(
    row: Dict,
    inference_stride: int,
    frames_inferred: int,
    frames_processed: int,
) -> Dict:
    frames_skipped = max(0, frames_processed - frames_inferred)
    inference_ratio = 0.0
    if frames_processed > 0:
        inference_ratio = frames_inferred / frames_processed

    row.update(
        {
            "inference_stride": inference_stride,
            "frames_inferred": frames_inferred,
            "frames_skipped": frames_skipped,
            "inference_ratio": round(inference_ratio, 3),
        }
    )
    return row


def process_source_localized(
    source: CaptureSource,
    model: YOLO,
    cfg: FallDetectionConfig,
    event_writer: CsvAppender,
    input_region: str,
    inference_stride: int,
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

    inference_stride = max(1, int(inference_stride))
    states: Dict[int, LocalizedTrackState] = {}
    events: List[OnlineFallEvent] = []
    frame_idx = 0
    frames_inferred = 0
    last_accepted_detection_frame: Optional[int] = None
    refractory_frames = max(1, int(refractory_seconds * fps))
    max_gap_frames = max(1, int(max_track_gap_seconds * fps))
    runtime_stats = RuntimeStats(started_at=time.perf_counter())

    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break

            process_started_at = time.perf_counter()
            ok = cap.grab()
            if not ok:
                break
            should_infer = frame_idx % inference_stride == 0
            observations = []

            if should_infer:
                ok, frame = cap.retrieve()
                if not ok:
                    break

                rgb_frame = _select_frame_region(frame, input_region)
                frame_height, frame_width = rgb_frame.shape[:2]
                results = model.track(
                    source=rgb_frame,
                    persist=frames_inferred > 0,
                    verbose=False,
                    conf=cfg.det_conf,
                    iou=cfg.det_iou,
                    tracker=cfg.tracker_cfg,
                )
                frames_inferred += 1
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
                    state = LocalizedTrackState(
                        track_id=obs.track_id,
                        fps=fps,
                        frame_height=obs.frame_height,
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
                    event = state.update_skipped(frame_idx)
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
                row = _event_to_row(event, source, fps, latency_s=frame_latency_s)
                row["inference_stride"] = inference_stride
                row["frames_inferred"] = frames_inferred
                event_writer.write(row)

            frame_idx += 1
            if stop_requested:
                summary = _summary_row(source, events, fps, frame_idx, runtime_stats)
                return _with_localized_metrics(summary, inference_stride, frames_inferred, frame_idx)
    finally:
        cap.release()

    summary = _summary_row(source, events, fps, frame_idx, runtime_stats)
    return _with_localized_metrics(summary, inference_stride, frames_inferred, frame_idx)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Localized/keyframe online fall detection that runs YOLO every N frames."
    )
    parser.add_argument("--model-path", default="yolo11n-pose.pt")
    parser.add_argument("--source", default=None, help="Video path, directory, stream URL, or camera index such as 0.")
    parser.add_argument("--videos-dir", default="videos", help="Used when --source is not provided.")
    parser.add_argument("--output-dir", default="outputs_localized")
    parser.add_argument("--events-csv", default=None, help="Fall-only event CSV path.")
    parser.add_argument("--summary-csv", default=None, help="Per-source summary CSV path.")
    parser.add_argument("--input-region", choices=["right", "left", "full"], default="right")
    parser.add_argument("--inference-stride", type=int, default=3, help="Run YOLO once every N frames.")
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
    parser.add_argument("--min-rapid-frames", type=int, default=1)
    parser.add_argument("--persistence-seconds", type=float, default=0.2)
    parser.add_argument("--displacement-min-ratio", type=float, default=0.12)
    parser.add_argument("--displacement-min-px", type=float, default=25.0)
    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    events_csv = Path(args.events_csv) if args.events_csv else output_dir / "localized_fall_events.csv"
    summary_csv = Path(args.summary_csv) if args.summary_csv else output_dir / "localized_fall_summary.csv"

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

    event_writer = CsvAppender(events_csv, LOCALIZED_EVENT_FIELDS)
    summary_writer = CsvAppender(summary_csv, LOCALIZED_SUMMARY_FIELDS)
    try:
        for source in sources:
            summary = process_source_localized(
                source=source,
                model=model,
                cfg=cfg,
                event_writer=event_writer,
                input_region=args.input_region,
                inference_stride=args.inference_stride,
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
                f"latency_s={summary['latency_s']}, "
                f"processing_fps={summary['processing_fps']}, "
                f"inference_ratio={summary['inference_ratio']}"
            )
    finally:
        event_writer.close()
        summary_writer.close()

    print(f"Wrote localized fall events to {events_csv}")
    print(f"Wrote localized summary to {summary_csv}")


if __name__ == "__main__":
    main()
