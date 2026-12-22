from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

print("\n========== FILE CHECK ==========")

paths = [
    "outputs/tracking/tactical_match/tactical_match_tracking_data.csv",
    "outputs/metrics/tactical_team_classification.csv",
    "outputs/metrics/player_track_quality_report.csv",
    "outputs/metrics/team_shape_reliable_only.csv",
    "outputs/metrics/team_shape_reliable_summary.csv",
    "outputs/tracking/tactical_match/tactical_match_team_labels.mp4",
    "data/raw/tactical_match.mp4",
]

for p in paths:
    f = ROOT / p
    print(("FOUND  " if f.exists() else "MISSING"), p)

print("\n========== HEATMAP FILES ==========")
heatmap_dir = ROOT / "outputs/plots"
for f in heatmap_dir.rglob("*heatmap*"):
    if f.is_file():
        print(f.relative_to(ROOT))

print("\n========== TRACKING DATA ==========")
tracking = pd.read_csv(
    ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
)

print("Columns:", tracking.columns.tolist())
print("Total rows:", len(tracking))
print("Frames:", tracking["frame"].nunique())
print("Frame range:", tracking["frame"].min(), "-", tracking["frame"].max())
print("\nClasses:")
print(tracking["class_name"].value_counts(dropna=False))

print("\n========== FRAME 268 ==========")
frame_data = tracking[tracking["frame"] == 268]
print("Total detections:", len(frame_data))
print(frame_data["class_name"].value_counts(dropna=False))
print("Unique track IDs:", frame_data["track_id"].nunique())

print("\n========== TEAM ASSIGNMENTS ==========")
teams = pd.read_csv(
    ROOT / "outputs/metrics/tactical_team_classification.csv"
)
print("Columns:", teams.columns.tolist())
print(teams.head())
print("\nTeam counts:")
print(teams["team"].value_counts(dropna=False))

print("\n========== TEAM SHAPE ==========")
shape_file = ROOT / "outputs/metrics/team_shape_reliable_only.csv"
if shape_file.exists():
    shape = pd.read_csv(shape_file)
    print("Rows:", len(shape))
    print("Columns:", shape.columns.tolist())
    print(shape.groupby("team").size())

print("\n========== DIAGNOSTIC COMPLETE ==========")
