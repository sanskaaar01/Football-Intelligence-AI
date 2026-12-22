from pathlib import Path
import pandas as pd
import numpy as np
import cv2
import json

ROOT = Path(__file__).resolve().parents[2]

TRACKING = ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
CALIBRATION = ROOT / "outputs/calibration/pitch_calibration.json"
OUTPUT = ROOT / "outputs/metrics/player_pitch_positions_experimental.csv"

df = pd.read_csv(TRACKING)
with open(CALIBRATION) as f:
    calibration = json.load(f)

H = np.array(calibration["homography"], dtype=np.float64)

players = df[df["class_name"] == "Player"].copy()

points = players[["foot_x", "foot_y"]].to_numpy(
    dtype=np.float32
).reshape(-1, 1, 2)

projected = cv2.perspectiveTransform(points, H).reshape(-1, 2)

players["pitch_x_metres_experimental"] = projected[:, 0]
players["pitch_y_metres_experimental"] = projected[:, 1]

players["inside_pitch_estimate"] = (
    players["pitch_x_metres_experimental"].between(0, 68)
    & players["pitch_y_metres_experimental"].between(0, 105)
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
players.to_csv(OUTPUT, index=False)

print("\nPLAYER POSITION PROJECTION COMPLETE")
print("Total player detections:", len(players))
print(
    "Estimated inside pitch:",
    players["inside_pitch_estimate"].sum()
)
print(
    "Estimated outside pitch:",
    (~players["inside_pitch_estimate"]).sum()
)
print("\nSample projected positions:")
print(
    players[
        ["frame", "track_id",
         "pitch_x_metres_experimental",
         "pitch_y_metres_experimental",
         "inside_pitch_estimate"]
    ].head(10).round(2).to_string(index=False)
)
print("\nSaved:", OUTPUT)
print("WARNING: Experimental only. Calibration is not validated.")
