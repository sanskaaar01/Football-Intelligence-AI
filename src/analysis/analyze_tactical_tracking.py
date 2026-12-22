from pathlib import Path
import cv2
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

VIDEO = ROOT / "outputs" / "tracking" / "tactical_match" / "tactical_match_tracked.mp4"
CSV = ROOT / "outputs" / "tracking" / "tactical_match" / "tactical_match_tracking_data.csv"

OUT = ROOT / "outputs" / "metrics"
PLOTS = ROOT / "outputs" / "plots"

OUT.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)

players = df[df["class_name"] == "Player"].copy()

# Summarise individual tracking IDs
summary = players.groupby("track_id").agg(
    detections=("frame", "count"),
    first_frame=("frame", "min"),
    last_frame=("frame", "max"),
    avg_confidence=("confidence", "mean"),
    avg_x=("center_x", "mean"),
    avg_y=("center_y", "mean")
).reset_index()

summary["frame_span"] = (
    summary["last_frame"] - summary["first_frame"] + 1
)

summary["coverage"] = (
    summary["detections"] / summary["frame_span"]
)

summary = summary.sort_values(
    "detections", ascending=False
)

summary_path = OUT / "tactical_player_track_summary.csv"
summary.to_csv(summary_path, index=False)

# Extract representative annotated frames
cap = cv2.VideoCapture(str(VIDEO))

fps = cap.get(cv2.CAP_PROP_FPS)
duration = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / fps

times = [2, 6, 10, 14, 18, 22, 26]

frames = []

for t in times:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    success, frame = cap.read()

    if success:
        frame = cv2.resize(frame, (640, 360))
        cv2.putText(
            frame,
            f"Tracking inspection: {t}s",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )
        frames.append(frame)

cap.release()

if frames:
    sheet = np.zeros((1440, 1280, 3), dtype=np.uint8)

    for i, frame in enumerate(frames):
        x = (i % 2) * 640
        y = (i // 2) * 360
        sheet[y:y+360, x:x+640] = frame

    contact_path = PLOTS / "tactical_tracking_contact_sheet.jpg"
    cv2.imwrite(str(contact_path), sheet)
else:
    raise RuntimeError("Could not extract annotated frames.")

print("\nTRACKING QUALITY INSPECTION")
print("Video duration:", round(duration, 2), "seconds")
print("Player track IDs:", len(summary))
print("Player detections:", len(players))
print("Average track detections:", round(summary["detections"].mean(), 2))
print("Median track detections:", round(summary["detections"].median(), 2))

print("\nTOP 15 PLAYER TRACKS")
print(summary.head(15).round(3).to_string(index=False))

print("\nSAVED:")
print(summary_path)
print(contact_path)
