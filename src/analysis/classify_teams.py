from pathlib import Path
import cv2
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

VIDEO = ROOT / "data/raw/tactical_match.mp4"
CSV = ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
OUT = ROOT / "outputs/metrics"

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)
players = df[df["class_name"] == "Player"].copy()

# Use consistently detected tracks
track_counts = players.groupby("track_id").size()
selected_ids = track_counts[track_counts >= 50].index

cap = cv2.VideoCapture(str(VIDEO))
results = []

for track_id in selected_ids:
    track = players[players["track_id"] == track_id]
    track = track.sort_values("confidence", ascending=False).head(15)

    white_scores = []
    gold_scores = []

    for _, row in track.iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame"]))
        ok, frame = cap.read()

        if not ok:
            continue

        x1, y1, x2, y2 = [
            int(row[k]) for k in ["x1", "y1", "x2", "y2"]
        ]

        h, w = frame.shape[:2]
        bw, bh = x2-x1, y2-y1

        # Central upper-body jersey region
        xa = max(0, x1 + int(bw * 0.20))
        xb = min(w, x2 - int(bw * 0.20))
        ya = max(0, y1 + int(bh * 0.15))
        yb = min(h, y1 + int(bh * 0.55))

        if xb <= xa or yb <= ya:
            continue

        crop = frame[ya:yb, xa:xb]

        if crop.shape[0] < 5 or crop.shape[1] < 5:
            continue

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv)

        # White jersey pixels
        white = (S < 75) & (V > 145)

        # Gold/yellow jersey pixels
        gold = (
            (H >= 8) & (H <= 38) &
            (S > 65) & (V > 65)
        )

        # Ignore very dark pixels
        valid = V > 45
        total = max(int(valid.sum()), 1)

        white_scores.append(float((white & valid).sum() / total))
        gold_scores.append(float((gold & valid).sum() / total))

    if not white_scores:
        continue

    white_score = float(np.median(white_scores))
    gold_score = float(np.median(gold_scores))

    difference = abs(white_score - gold_score)

    if difference < 0.06:
        team = "Unknown"
    elif white_score > gold_score:
        team = "Team A - White"
    else:
        team = "Team B - Gold"

    results.append({
        "track_id": int(track_id),
        "detections": int(track_counts[track_id]),
        "samples": len(white_scores),
        "white_score": white_score,
        "gold_score": gold_score,
        "team": team
    })

cap.release()

result_df = pd.DataFrame(results)

if result_df.empty:
    raise RuntimeError("No player tracks could be classified.")

result_df = result_df.sort_values(
    ["team", "detections"],
    ascending=[True, False]
)

output = OUT / "tactical_team_classification.csv"
result_df.to_csv(output, index=False)

print("\nTEAM CLASSIFICATION COMPLETE")
print("\nTEAM COUNTS")
print(result_df["team"].value_counts().to_string())

print("\nPLAYER ASSIGNMENTS")
print(result_df.to_string(index=False))

print("\nSaved:", output)
