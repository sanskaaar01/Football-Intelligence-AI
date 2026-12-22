from pathlib import Path
import argparse
import csv
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "experiments" / "soccana_yolo26n_640" / "weights" / "best.pt"
OUTPUT_DIR = ROOT / "outputs" / "tracking"
TRACKER = "bytetrack.yaml"
IMAGE_SIZE = 960


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    args = parser.parse_args()

    source = Path(args.source)
    if not source.is_absolute():
        source = ROOT / source

    if not source.exists():
        raise FileNotFoundError(f"Video not found: {source}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    video_name = source.stem
    output_video = OUTPUT_DIR / f"{video_name}_tracked.mp4"
    output_csv = OUTPUT_DIR / f"{video_name}_tracking_data.csv"

    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("Could not read video properties.")

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create output video.")

    columns = [
        "frame",
        "timestamp_seconds",
        "track_id",
        "class_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "center_x",
        "center_y"
    ]

    frame_number = 0
    total_detections = 0
    unique_ids = set()

    print(f"Processing: {source.name}")
    print(f"Frames: {total_frames}")
    print("Starting streaming tracking...")

    try:
        with open(output_csv, "w", newline="", encoding="utf-8") as file:
            csv_writer = csv.DictWriter(file, fieldnames=columns)
            csv_writer.writeheader()

            results = model.track(
                source=str(source),
                imgsz=IMAGE_SIZE,
                conf=0.15,
                tracker=TRACKER,
                persist=True,
                stream=True,
                verbose=False,
                device=0
            )

            for result in results:
                frame_number += 1
                annotated = result.plot()

                if result.boxes is not None and result.boxes.id is not None:
                    boxes = result.boxes
                    ids = boxes.id.cpu().numpy().astype(int)
                    coords = boxes.xyxy.cpu().numpy()
                    classes = boxes.cls.cpu().numpy().astype(int)
                    confidences = boxes.conf.cpu().numpy()

                    for track_id, box, class_id, confidence in zip(
                        ids, coords, classes, confidences
                    ):
                        x1, y1, x2, y2 = map(float, box)
                        center_x = (x1 + x2) / 2
                        center_y = (y1 + y2) / 2

                        unique_ids.add(int(track_id))
                        total_detections += 1

                        csv_writer.writerow({
                            "frame": frame_number,
                            "timestamp_seconds": round(frame_number / fps, 3),
                            "track_id": int(track_id),
                            "class_id": int(class_id),
                            "class_name": result.names[int(class_id)],
                            "confidence": round(float(confidence), 5),
                            "x1": round(x1, 2),
                            "y1": round(y1, 2),
                            "x2": round(x2, 2),
                            "y2": round(y2, 2),
                            "center_x": round(center_x, 2),
                            "center_y": round(center_y, 2)
                        })

                writer.write(annotated)

                if frame_number % 50 == 0:
                    print(f"Processed {frame_number}/{total_frames} frames")

    finally:
        writer.release()

    print("\nTRACKING COMPLETE")
    print("Frames processed:", frame_number)
    print("Total tracked detections:", total_detections)
    print("Unique track IDs:", len(unique_ids))
    print("Video:", output_video)
    print("CSV:", output_csv)


if __name__ == "__main__":
    main()
