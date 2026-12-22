import pandas as pd
from pathlib import Path

root = Path.cwd()

tracking = pd.read_csv(
    root / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
)
teams = pd.read_csv(
    root / "outputs/metrics/tactical_team_classification.csv"
)

tracking = tracking[tracking["class_name"] == "Player"].copy()
tracking["team"] = tracking["track_id"].map(
    dict(zip(teams["track_id"], teams["team"]))
)

rows = []

for track_id, group in tracking.groupby("track_id"):
    group = group.sort_values("frame")

    if len(group) < 10:
        continue

    rows.append({
        "track_id": track_id,
        "team": group["team"].iloc[0],
        "detections": len(group),
        "first_frame": group["frame"].min(),
        "last_frame": group["frame"].max(),
        "duration_seconds": (
            group["frame"].max() - group["frame"].min()
        ) / 25,
        "average_confidence": group["confidence"].mean()
    })

report = pd.DataFrame(rows)
report = report.sort_values("detections", ascending=False)

output = root / "outputs/metrics/track_consistency_report.csv"
report.to_csv(output, index=False)

print("\nTRACK CONSISTENCY REPORT")
print("Total tracks:", len(report))
print("\nTracks by team:")
print(report["team"].value_counts().to_string())

print("\nLongest tracks:")
print(report.head(20).round(3).to_string(index=False))

print("\nSaved:", output)
