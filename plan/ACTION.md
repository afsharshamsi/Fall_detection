# ACTION LOG

## Step 1 - Fall Detection Modules Added
- Added `fall_detector/` package with:
  - `config.py`
  - `models.py`
  - `tracking.py`
  - `features.py`
  - `classifier.py`
  - `pipeline.py`
  - `signal_utils.py`
  - `__init__.py`
- Added `run_fall_detection.py` CLI runner
- Updated `test.py` to use the modular pipeline

## Step 2 - Docker and Dependency Setup Added
- Added `requirements.txt`
- Added `Dockerfile`
- Added `docker-compose.yml`
- Added `.dockerignore`

## Step 3 - Tracker Dependency Fix
- Updated `requirements.txt` to include `lap>=0.5.12` (required by Ultralytics tracking)

## Step 4 - Fall Classifier Logic Update
- Updated `fall_detector/classifier.py` to improve persistence detection logic
- Updated fall thresholds in `fall_detector/config.py`:
  - `min_rapid_frames: 3 -> 2`
  - `displacement_min_px: 35.0 -> 25.0`
- Updated matching CLI defaults in `run_fall_detection.py`

## Step 5 - CSV Export Robustness Fix
- Updated `_write_summary_csv` in `run_fall_detection.py` to use union of row keys
- Fixes CSV writing when metric columns differ between `fall` and `no_fall` rows

## Step 6 - Result Video Export Added
- Updated `fall_detector/pipeline.py` to render and save annotated result videos
- Output video is now saved inside each per-video output folder with the exact input filename
- Added `save_result_video` config flag in `fall_detector/config.py`
- Added CLI switch `--no-save-result-video` in `run_fall_detection.py`

## Step 7 - Git Ignore Setup
- Added project `.gitignore` for:
  - Python cache/artifact files
  - Local virtual environments and tooling caches
  - Input/output data folders (`videos/`, `outputs/`, `outputs_test/`)
  - Local model artifacts (`*.pt`, `*.pth`)

## Step 8 - macOS Junk Ignore Hardening
- Updated `.gitignore` with:
  - `**/.DS_Store`
  - `._*`
- Removed tracked `.DS_Store` files from git index (kept local files)
