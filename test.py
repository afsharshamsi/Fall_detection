from pathlib import Path

from ultralytics import YOLO

from fall_detector import FallDetectionConfig, predict_video


def main():
    cfg = FallDetectionConfig(
        model_path=Path("yolo11n-pose.pt"),
        output_dir=Path("outputs"),
        save_debug_csv=True,
    )
    model = YOLO(str(cfg.model_path))
    prediction = predict_video("videos/fall-05-cam0.mp4", model=model, cfg=cfg)
    print(
        f"video={Path(prediction.video_path).name}, "
        f"label={prediction.label}, "
        f"confidence={prediction.confidence:.3f}, "
        f"event_frame={prediction.event_frame}"
    )


if __name__ == "__main__":
    main()
