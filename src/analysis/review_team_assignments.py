from pathlib import Path
import cv2
import pandas as pd
import numpy as np
import math

ROOT = Path(__file__).resolve().parents[2]

video_path = ROOT / "data/raw/tactical_match.mp4"
tracking_path = ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
quality_path = ROOT / "outputs/metrics/player_track_quality_report.csv"

tracking = pd.read_csv(tracking_path)
quality = pd.read_csv(quality_path)

reliable = quality[quality["quality_status"] == "Reliable candidate"]

cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise RuntimeError("Cannot open tactical video.")

tiles = []
for _, row in reliable.iterrows():
    tid = int(row["track_id"])
    team = str(row["team"])

    detections = tracking[
        (tracking["track_id"] == tid) &
        (tracking["class_name"].astype(str).str.lower() == "player")
    ].copy()

    if detections.empty:
        continue

    # Select a representative detection near the middle of the track
    det = detections.iloc[len(detections) // 2]
    frame_no = int(det["frame"])

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, frame = cap.read()
    if not ok:
        continue

    x1, y1 = int(det["x1"]), int(det["y1"])
    x2, y2 = int(det["x2"]), int(det["y2"])

    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        continue

    crop = cv2.resize(crop, (140, 180))
    cv2.rectangle(crop, (0, 0), (139, 179), (255, 255, 255), 2)

    label = f"ID {tid} | {team.replace('Team ', '')}"
    cv2.putText(crop, label[:21], (4, 172),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

    tiles.append((team, crop))

cap.release()

teams_order = ["Team A - White", "Team B - Gold"]
columns = 5
rows = math.ceil(len(tiles) / columns)

sheet = np.zeros((rows * 190, columns * 150, 3), dtype=np.uint8)

for i, (team, crop) in enumerate(tiles):
    x = (i % columns) * 150 + 5
    y = (i // columns) * 190 + 5
    sheet[y:y+180, x:x+140] = crop

out = ROOT / "outputs/plots/team_assignment_review"
out.mkdir(parents=True, exist_ok=True)

path = out / "reliable_track_crops.jpg"
cv2.imwrite(str(path), sheet)

print("Reliable candidates:", len(reliable))
print("Crops created:", len(tiles))
print("Saved:", path)
