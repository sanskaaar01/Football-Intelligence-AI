from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

tracking = pd.read_csv(
    ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
)
teams = pd.read_csv(
    ROOT / "outputs/metrics/tactical_team_classification.csv"
)

def col(df, names):
    for name in names:
        if name in df.columns:
            return name
    raise ValueError(f"Missing column. Available: {list(df.columns)}")

id_col = col(tracking, ["track_id", "tracker_id", "id"])
frame_col = col(tracking, ["frame", "frame_id"])
class_col = col(tracking, ["class_name", "class", "name"])
conf_col = col(tracking, ["confidence", "conf"])
x1 = col(tracking, ["x1", "xmin", "left"])
y1 = col(tracking, ["y1", "ymin", "top"])
x2 = col(tracking, ["x2", "xmax", "right"])
y2 = col(tracking, ["y2", "ymax", "bottom"])

team_id = col(teams, ["track_id", "tracker_id", "id"])
team_name = col(teams, ["team", "team_name", "assigned_team"])

players = tracking[
    tracking[class_col].astype(str).str.lower().str.contains("player")
].copy()

players[frame_col] = pd.to_numeric(players[frame_col], errors="coerce")
players[id_col] = pd.to_numeric(players[id_col], errors="coerce")
players[conf_col] = pd.to_numeric(players[conf_col], errors="coerce")

players["cx"] = (
    pd.to_numeric(players[x1], errors="coerce") +
    pd.to_numeric(players[x2], errors="coerce")
) / 2 / 1920

players["cy"] = pd.to_numeric(players[y2], errors="coerce") / 1080

lookup = teams[[team_id, team_name]].copy()
lookup[team_id] = pd.to_numeric(lookup[team_id], errors="coerce")
lookup = lookup.drop_duplicates(team_id)

players = players.merge(
    lookup,
    left_on=id_col,
    right_on=team_id,
    how="left"
)

records = []

for track_id, group in players.groupby(id_col):
    group = group.sort_values(frame_col)

    frames = group[frame_col].dropna().astype(int)
    if frames.empty:
        continue

    span = int(frames.max() - frames.min() + 1)
    detections = len(group)
    coverage = detections / span if span else 0

    records.append({
        "track_id": int(track_id),
        "team": group[team_name].iloc[0] if group[team_name].notna().any() else "Unknown",
        "detections": detections,
        "first_frame": int(frames.min()),
        "last_frame": int(frames.max()),
        "duration_frames": span,
        "coverage": round(coverage, 4),
        "average_confidence": round(group[conf_col].mean(), 4),
        "position_std_x": round(group["cx"].std(), 4),
        "position_std_y": round(group["cy"].std(), 4)
    })

report = pd.DataFrame(records)

report["quality_status"] = np.where(
    (report["detections"] >= 100) &
    (report["coverage"] >= 0.70) &
    (report["average_confidence"] >= 0.50),
    "Reliable candidate",
    "Review"
)

report = report.sort_values(
    ["quality_status", "detections"],
    ascending=[True, False]
)

output = ROOT / "outputs/metrics/player_track_quality_report.csv"
report.to_csv(output, index=False)

print("\nPLAYER TRACK QUALITY REPORT")
print("Total player tracks:", len(report))
print("\nQuality distribution:")
print(report["quality_status"].value_counts().to_string())

print("\nTeam distribution:")
print(report.groupby(["team", "quality_status"]).size().to_string())

print("\nTop tracks:")
print(report.head(15).to_string(index=False))

print("\nSaved:", output)
print("\nNOTE: Reliable candidate is a screening label, not proof of correct identity.")
