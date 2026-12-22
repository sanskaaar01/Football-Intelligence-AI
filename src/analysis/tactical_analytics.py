from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

TRACKING = ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
TEAMS = ROOT / "outputs/metrics/tactical_team_classification.csv"
OUT = ROOT / "outputs/metrics"

df = pd.read_csv(TRACKING)
teams = pd.read_csv(TEAMS)

team_map = dict(zip(teams["track_id"], teams["team"]))

players = df[df["class_name"] == "Player"].copy()
players["team"] = players["track_id"].map(team_map)

players = players[
    players["team"].isin(["Team A - White", "Team B - Gold"])
].copy()

# Use bottom-centre position as approximate ground location.
players["pitch_x"] = players["foot_x"] / 1920
players["pitch_y"] = players["foot_y"] / 1080

results = []

for frame, frame_data in players.groupby("frame"):

    for team_name, team_data in frame_data.groupby("team"):

        # Avoid calculating metrics with fewer than 5 players.
        if len(team_data) < 5:
            continue

        x = team_data["pitch_x"].to_numpy()
        y = team_data["pitch_y"].to_numpy()

        width = np.max(x) - np.min(x)
        length = np.max(y) - np.min(y)

        center_x = np.mean(x)
        center_y = np.mean(y)

        distances = np.sqrt(
            (x - center_x)**2 + (y - center_y)**2
        )

        compactness = np.mean(distances)

        # Approximate defensive line:
        # 20th percentile of player Y positions.
        defensive_line = np.percentile(y, 20)

        results.append({
            "frame": int(frame),
            "timestamp_seconds": frame / 25,
            "team": team_name,
            "player_count": len(team_data),
            "team_width_normalized": width,
            "team_length_normalized": length,
            "team_center_x": center_x,
            "team_center_y": center_y,
            "compactness_normalized": compactness,
            "defensive_line_y": defensive_line
        })

result = pd.DataFrame(results)

if result.empty:
    raise RuntimeError("No tactical metrics could be calculated.")

output = OUT / "tactical_metrics.csv"
result.to_csv(output, index=False)

print("\nTACTICAL ANALYTICS COMPLETE")
print("Frames analysed:", result["frame"].nunique())
print("Metric records:", len(result))
print("\nAVERAGE TEAM METRICS")
print(
    result.groupby("team")[
        [
            "team_width_normalized",
            "team_length_normalized",
            "compactness_normalized",
            "defensive_line_y"
        ]
    ].mean().round(4).to_string()
)
print("\nSaved:", output)
