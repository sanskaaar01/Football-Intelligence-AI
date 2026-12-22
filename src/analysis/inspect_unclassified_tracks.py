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

unknown = tracking[tracking["team"].isna()]

print("\nUNCLASSIFIED TRACK SUMMARY")
print("Total detections:", len(unknown))
print("Unique track IDs:", unknown["track_id"].nunique())

if not unknown.empty:
    summary = unknown.groupby("track_id").agg(
        detections=("frame", "count"),
        first_frame=("frame", "min"),
        last_frame=("frame", "max"),
        avg_confidence=("confidence", "mean")
    ).sort_values("detections", ascending=False)

    print("\nUnclassified tracks:")
    print(summary.round(3).to_string())

    summary.to_csv(
        root / "outputs/metrics/unclassified_tracks.csv"
    )

print("\nDone.")
