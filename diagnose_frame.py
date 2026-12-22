from pathlib import Path
import pandas as pd

root = Path.cwd()

tracking = pd.read_csv(
    root / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
)
teams = pd.read_csv(
    root / "outputs/metrics/tactical_team_classification.csv"
)
quality = pd.read_csv(
    root / "outputs/metrics/player_track_quality_report.csv"
)

players = tracking[
    (tracking["frame"] == 268) &
    (tracking["class_name"] == "Player")
].copy()

players["track_id"] = pd.to_numeric(players["track_id"], errors="coerce")

players = players.merge(
    teams[["track_id", "team"]].drop_duplicates("track_id"),
    on="track_id",
    how="left"
)

players = players.merge(
    quality[["track_id", "quality_status"]].drop_duplicates("track_id"),
    on="track_id",
    how="left"
)

players["x"] = (players["x1"] + players["x2"]) / 2 / 1920
players["y"] = players["y2"] / 1080

print("\nFRAME 268 PLAYER DIAGNOSTIC")
print("Total players:", len(players))
print("Assigned teams:", players["team"].value_counts(dropna=False).to_dict())
print("Quality:", players["quality_status"].value_counts(dropna=False).to_dict())

print("\nPLAYER POSITIONS")
print(players[[
    "track_id", "team", "quality_status", "x", "y"
]].to_string(index=False))

print("\nUnique coordinates:", players[["x", "y"]].drop_duplicates().shape[0])
