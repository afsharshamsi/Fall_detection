from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

from ultralytics import YOLO

from fall_detector import FallDetectionConfig, predict_video
from fall_detector.pipeline import predictions_to_dicts


def _list_videos(videos_dir: Path) -> List[Path]:
    if not videos_dir.exists():
        raise FileNotFoundError(f"Videos directory not found: {videos_dir}")
    video_exts = {".mp4", ".mov", ".avi", ".mkv"}
    return sorted([p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in video_exts])


def _write_summary_csv(rows, output_csv: Path):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    headers = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                headers.append(key)
    with output_csv.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Fall detection pipeline using YOLO pose + postprocessing.")
    parser.add_argument("--model-path", default="yolo11n-pose.pt")
    parser.add_argument("--videos-dir", default="videos")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--save-debug-csv", action="store_true")
    parser.add_argument("--no-save-result-video", action="store_true")
    parser.add_argument("--assert-label", choices=["fall", "no_fall"], default=None)

    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--det-iou", type=float, default=0.5)
    parser.add_argument("--min-visible-keypoints", type=int, default=5)
    parser.add_argument("--keypoint-conf-threshold", type=float, default=0.35)
    parser.add_argument("--min-track-frames", type=int, default=12)
    parser.add_argument("--velocity-threshold", type=float, default=140.0)
    parser.add_argument("--min-rapid-frames", type=int, default=2)
    parser.add_argument("--persistence-seconds", type=float, default=0.8)
    parser.add_argument("--displacement-min-ratio", type=float, default=0.12)
    parser.add_argument("--displacement-min-px", type=float, default=25.0)
    return parser.parse_args()


def main():
    args = parse_args()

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
        save_debug_csv=args.save_debug_csv,
        save_result_video=not args.no_save_result_video,
        output_dir=Path(args.output_dir),
    )

    videos = _list_videos(Path(args.videos_dir))
    if not videos:
        raise RuntimeError(f"No videos found in {args.videos_dir}")

    model = YOLO(str(cfg.model_path))
    predictions = []
    for video_path in videos:
        prediction = predict_video(str(video_path), model=model, cfg=cfg)
        predictions.append(prediction)
        print(
            f"{video_path.name}: label={prediction.label}, "
            f"confidence={prediction.confidence:.3f}, "
            f"event_frame={prediction.event_frame}, "
            f"track_len={prediction.selected_track_length}"
        )

    rows = predictions_to_dicts(predictions)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions.json").write_text(json.dumps(rows, indent=2))
    _write_summary_csv(rows, output_dir / "predictions.csv")

    if args.assert_label is not None:
        bad = [r for r in rows if r["label"] != args.assert_label]
        if bad:
            names = ", ".join(Path(r["video_path"]).name for r in bad)
            raise SystemExit(f"Assertion failed. Expected '{args.assert_label}' for all videos, but got mismatches: {names}")
        print(f"Assertion passed: all videos predicted as '{args.assert_label}'.")


if __name__ == "__main__":
    main()
