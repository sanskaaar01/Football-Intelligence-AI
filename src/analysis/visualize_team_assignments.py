from pathlib import Path
import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

VIDEO = ROOT / "data/raw/tactical_match.mp4"
CSV = ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
TEAMS = ROOT / "outputs/metrics/tactical_team_classification.csv"

OUTPUT = ROOT / "outputs/tracking/tactical_match/tactical_match_team_labels.mp4"

tracking = pd.read_csv(CSV)
classification = pd.read_csv(TEAMS)

team_map = dict(zip(classification["track_id"], classification["team"]))

cap = cv2.VideoCapture(str(VIDEO))

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter(
    str(OUTPUT),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not cap.isOpened() or not writer.isOpened():
    raise RuntimeError("Could not open video or create output.")

grouped = {
    int(frame): group
    for frame, group in tracking.groupby("frame")
}

frame_number = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    for _, row in grouped.get(frame_number, pd.DataFrame()).iterrows():
        if row["class_name"] != "Player":
            continue

        track_id = int(row["track_id"])
        team = team_map.get(track_id, "Unknown")

        if team == "Team A - White":
            color = (255, 80, 0)
            label = "TEAM A"
        elif team == "Team B - Gold":
            color = (0, 165, 255)
            label = "TEAM B"
        else:
            color = (150, 150, 150)
            label = "UNKNOWN"

        x1, y1, x2, y2 = [
            int(row[k]) for k in ["x1", "y1", "x2", "y2"]
        ]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            frame,
            f"{label} | ID {track_id}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    cv2.putText(
        frame,
        "BLUE: TEAM A   ORANGE: TEAM B   GREY: UNKNOWN",
        (25, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    writer.write(frame)
    frame_number += 1

cap.release()
writer.release()

print("\nTEAM-LABELLED VIDEO CREATED")
print("Frames:", frame_number)
print("Output:", OUTPUT)
