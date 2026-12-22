from pathlib import Path
import cv2
import pandas as pd
import numpy as np
import math

ROOT = Path(__file__).resolve().parents[2]

VIDEO = ROOT / "data" / "raw" / "tactical_match.mp4"
CSV = ROOT / "outputs" / "tracking" / "tactical_match" / "tactical_match_tracking_data.csv"
OUT = ROOT / "outputs" / "plots" / "team_classification"

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)
players = df[df["class_name"] == "Player"].copy()

summary = players.groupby("track_id").agg(
    detections=("frame", "count")
).sort_values("detections", ascending=False)

top_ids = summary.head(20).index.tolist()

cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)

crops = []

for track_id in top_ids:
    track = players[players["track_id"] == track_id].sort_values("frame")

    if len(track) < 3:
        continue

    selected = track.iloc[
        [int((len(track)-1)*q) for q in [0.2, 0.5, 0.8]]
    ]

    for _, row in selected.iterrows():
        frame_number = int(row["frame"])

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = cap.read()

        if not success:
            continue

        x1, y1, x2, y2 = [
            int(row[k]) for k in ["x1", "y1", "x2", "y2"]
        ]

        h, w = frame.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        # Focus on upper body / jersey area.
        torso = frame[
            y1 + int((y2-y1)*0.15):
            y1 + int((y2-y1)*0.65),
            x1 + int((x2-x1)*0.15):
            x1 + int((x2-x1)*0.85)
        ]

        if torso.size == 0:
            continue

        torso = cv2.resize(torso, (120, 150))

        cv2.putText(
            torso,
            f"ID {track_id}",
            (4, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1
        )

        crops.append(torso)

cap.release()

if not crops:
    raise RuntimeError("No player crops could be extracted.")

columns = 10
cell_w, cell_h = 120, 150
rows = math.ceil(len(crops) / columns)

sheet = np.zeros(
    (rows * cell_h, columns * cell_w, 3),
    dtype=np.uint8
)

for i, crop in enumerate(crops):
    x = (i % columns) * cell_w
    y = (i // columns) * cell_h
    sheet[y:y+cell_h, x:x+cell_w] = crop

path = OUT / "player_jersey_contact_sheet.jpg"
cv2.imwrite(str(path), sheet)

print("\nPLAYER JERSEY CROPS CREATED")
print("Unique players sampled:", len(top_ids))
print("Crops extracted:", len(crops))
print("Output:", path)
