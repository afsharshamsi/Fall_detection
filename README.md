# Fall Detection (YOLO Pose + Rule-Based Postprocessing)

This project detects falls from video using YOLO pose tracking plus temporal motion rules.

It includes:
- `run_fall_detection.py`: offline batch prediction for videos in a folder
- `online_fall_detection.py`: causal/online detection for video files, streams, or camera input
- `online_localization.py`: online detection with frame skipping (`--inference-stride`) for faster runtime

## 1. Requirements

- Python 3.10+ (tested in this repo with Python 3.13)
- macOS or Linux

## 2. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Prepare Model and Videos

1. Place your pose model at project root (default expected name: `yolo11n-pose.pt`).
2. Put input videos in `videos/` (or pass a custom source/path via CLI flags).

Supported video extensions: `.mp4`, `.mov`, `.avi`, `.mkv`.

## 4. Run

### A) Offline batch pipeline (recommended first run)

```bash
python3 run_fall_detection.py --videos-dir videos --output-dir outputs
```

Useful options:
- `--save-debug-csv` writes per-video feature CSV
- `--no-save-result-video` disables annotated output video rendering
- `--assert-label fall` (or `no_fall`) for quick validation runs

### B) Online fall detection (causal)

Run on all videos in `videos/`:

```bash
python3 online_fall_detection.py --videos-dir videos --output-dir outputs
```

Run on webcam index `0`:

```bash
python3 online_fall_detection.py --source 0 --output-dir outputs
```

### C) Localized online mode (faster inference)

```bash
python3 online_localization.py --videos-dir videos --output-dir outputs_localized --inference-stride 3
```

## 5. Outputs

### `run_fall_detection.py`
- `outputs/predictions.json`
- `outputs/predictions.csv`
- Optional per-video folder: `outputs/<video_stem>/`
- Optional annotated video: `outputs/<video_stem>/<original_video_name>`
- Optional feature CSV: `outputs/<video_stem>/features.csv`

### `online_fall_detection.py`
- `outputs/online_fall_events.csv`
- `outputs/online_fall_summary.csv`

### `online_localization.py`
- `outputs_localized/localized_fall_events.csv`
- `outputs_localized/localized_fall_summary.csv`

## 6. Notes

- The pipeline is designed for side-by-side videos and defaults to the **right half** as RGB input.
- For online scripts, you can change region with `--input-region right|left|full`.
- If a model or track is not found, lower thresholds like `--min-track-frames` or `--min-visible-keypoints`.
