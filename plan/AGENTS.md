# Fall Detection Plan (RGB Side Only)

## Goal
Build a robust post-processing pipeline on top of YOLO pose outputs to decide `fall` vs `no_fall` per video, focusing only on the RGB half (right side) of each side-by-side video.

All current videos in `videos/` are positive fall examples.

## Scope For This Phase
- Define and approve plan only.
- No implementation yet.
- After approval: create Docker setup, install dependencies, implement pipeline.

## Key Challenges
- Side-by-side frame contains depth (left) + RGB (right); we must ignore left side.
- YOLO pose can produce false positives (non-human objects detected as people).
- Multiple detections per frame; we need one main subject track.
- Fall decision should use vertical motion toward ground (Y magnitude + velocity trends).

## High-Level Approach
1. Preprocess frames to RGB region of interest (right half).
2. Run pose tracking on the cropped RGB region.
3. Select the primary human track and reject noisy/false tracks.
4. Compute fall features from keypoint Y dynamics over time.
5. Apply rule-based decision logic for `fall` / `no_fall`.
6. Emit per-video prediction + diagnostic metrics.

## Detailed Plan

### Phase 1: Project Structure + Configuration
- Add configurable paths and thresholds (video path, confidence, fps assumptions).
- Use a deterministic script entry point (CLI or config constants).
- Keep thresholds centralized for quick tuning.

### Phase 2: RGB-Only Frame Handling
- For each frame, split width in half.
- Keep only right half (`rgb_frame = frame[:, W/2:W]`).
- Run all downstream processing only on this crop.

Reason: this removes depth-camera artifacts and reduces false tracking on the left panel.

### Phase 3: Pose Tracking + Candidate Filtering
- Run YOLO pose tracking on RGB crop.
- For each detection/track, compute quality signals:
- Number of visible keypoints (confidence above threshold).
- Temporal consistency (track exists across enough frames).
- Box/keypoint geometry plausibility (human-like height/width ratio, non-tiny area).
- Reject low-quality tracks.

### Phase 4: Primary Subject Selection
- If multiple valid tracks exist, score each by:
- Track duration (longer is better).
- Mean keypoint confidence.
- Spatial prior (if needed: track near scene center/right focus area).
- Choose one main track per video and keep its time series.

### Phase 5: Fall Feature Engineering (Y + Velocity)
From primary track keypoints (especially hips, shoulders, knees, ankles):
- `body_center_y(t)`: mean Y of torso/hip keypoints.
- `lowest_keypoint_y(t)`: max Y among reliable lower-body points.
- `delta_y(t)`: frame-to-frame increase in downward direction.
- `v_y(t)`: smoothed vertical velocity (`dy/dt`).
- `a_y(t)`: optional acceleration spike.
- `body_height_px(t)`: proxy for posture collapse (standing -> lying changes geometry).

Smoothing:
- Apply moving average / median filter to reduce jitter.

### Phase 6: Rule-Based Fall Decision
Classify as `fall` when all (or most) conditions are met within a short window:
- Rapid downward motion event:
- `v_y` exceeds threshold for N consecutive frames (toward ground).
- Significant displacement:
- `body_center_y` or `lowest_keypoint_y` moves downward by a minimum pixel ratio.
- Post-event ground proximity / low posture persistence:
- Subject remains near floor region for M frames (not just brief bending).

Output:
- `fall` or `no_fall`
- confidence score from rule satisfaction ratio
- timestamp/frame index of detected event

### Phase 7: Validation on Current Videos
- Run pipeline on:
- `videos/fall-05-cam0.mp4`
- `videos/fall-11-cam0.mp4`
- `videos/fall-13-cam0.mp4`
- Verify all are detected as `fall`.
- Save debug artifacts:
- CSV of per-frame features
- optional annotated output video with tracked subject and event marker

### Phase 8: Preparation for Future Negative Videos
- Keep thresholds configurable.
- Add quick evaluation script to print confusion-ready table:
- `video_name, predicted_label, event_frame, score`
- This will make tuning easy once normal/no-fall videos are added.

## Docker Plan (After Approval)
1. Create `Dockerfile` with Python base image.
2. Install system deps needed by OpenCV/Ultralytics.
3. Install Python deps (`ultralytics`, `opencv-python`, `numpy`, etc.).
4. Mount project folder and run inference script in container.
5. Add `docker-compose.yml` (optional but recommended) for simple run commands.

## Deliverables After Implementation
- Dockerized runnable environment.
- Fall detection script (RGB side only, primary subject only).
- Configurable thresholds.
- Per-video predictions.
- Optional debug outputs (CSV/annotated video).

## Acceptance Criteria
- Pipeline ignores left (depth) half and uses only right (RGB) half.
- Primary human track is selected robustly despite occasional false detections.
- Current three known fall videos are predicted as `fall`.
- Code runs in Docker without local dependency setup.

## Questions To Confirm Before Implementation
1. Should we output only one final label per video (`fall`/`no_fall`), or also frame-level fall flags?
2. Do you want strict real-time compatibility now, or can we optimize for offline accuracy first?
3. For thresholding, do you prefer hard-coded defaults in code first, or a separate config file from day one?
