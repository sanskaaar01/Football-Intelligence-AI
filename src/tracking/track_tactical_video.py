from pathlib import Path
import cv2
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

VIDEO = ROOT / "data" / "raw" / "tactical_match.mp4"
MODEL_PATH = ROOT / "experiments" / "soccana_yolo26n_640" / "weights" / "best.pt"

OUT = ROOT / "outputs" / "tracking" / "tactical_match"
OUT.mkdir(parents=True, exist_ok=True)

VIDEO_OUT = OUT / "tactical_match_tracked.mp4"
CSV_OUT = OUT / "tactical_match_tracking_data.csv"

if not VIDEO.exists():
    raise FileNotFoundError(VIDEO)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

writer = cv2.VideoWriter(
    str(VIDEO_OUT),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video.")

model = YOLO(str(MODEL_PATH))

records = []
unique_ids = set()
frame_count = 0

print("\nSTARTING FULL TACTICAL VIDEO TRACKING")
print("Frames:", total_frames)
print("Resolution:", width, "x", height)
print("FPS:", fps)
print("Model: YOLO26n")
print("Tracker: ByteTrack")
print("Inference size: 960")

try:
    results = model.track(
        source=str(VIDEO),
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        imgsz=960,
        conf=0.15,
        device=0,
        verbose=False
    )

    for result in results:
        frame_count += 1
        annotated = result.plot()
        writer.write(annotated)

        if result.boxes is None:
            continue

        boxes = result.boxes
        ids = boxes.id

        if ids is None:
            continue

        ids = ids.int().cpu().tolist()
        coords = boxes.xyxy.cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()

        for track_id, box, class_id, confidence in zip(
            ids, coords, classes, confidences
        ):
            x1, y1, x2, y2 = box
            class_name = model.names[class_id]

            unique_ids.add(track_id)

            records.append({
                "frame": frame_count - 1,
                "timestamp_seconds": (frame_count - 1) / fps,
                "track_id": track_id,
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "center_x": (x1 + x2) / 2,
                "center_y": (y1 + y2) / 2,
                "foot_x": (x1 + x2) / 2,
                "foot_y": y2
            })

        if frame_count % 50 == 0:
            print(
                f"Processed {frame_count}/{total_frames} frames | "
                f"Unique IDs: {len(unique_ids)}"
            )

finally:
    writer.release()

df = pd.DataFrame(records)
df.to_csv(CSV_OUT, index=False)

print("\nFULL VIDEO TRACKING COMPLETE")
print("Frames processed:", frame_count)
print("Total tracked detections:", len(df))
print("Unique track IDs:", len(unique_ids))
print("Video:", VIDEO_OUT)
print("Tracking CSV:", CSV_OUT)

if not df.empty:
    print("\nCLASS SUMMARY")
    print(df.groupby("class_name").agg(
        detections=("track_id", "count"),
        unique_ids=("track_id", "nunique"),
        avg_confidence=("confidence", "mean")
    ).round(3).to_string())
