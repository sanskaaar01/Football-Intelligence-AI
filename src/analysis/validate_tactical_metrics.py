from pathlib import Path
import pandas as pd

root = Path.cwd()
metrics_path = root / "outputs/metrics/tactical_metrics.csv"
tracking_path = root / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"

m = pd.read_csv(metrics_path)
t = pd.read_csv(tracking_path)

print("\n========== COORDINATE VALIDATION ==========")
print(t[["foot_x", "foot_y"]].describe().round(2))

print("\n========== COORDINATE BOUNDS ==========")
print("X range:", t["foot_x"].min(), "to", t["foot_x"].max())
print("Y range:", t["foot_y"].min(), "to", t["foot_y"].max())

print("\n========== TEAM METRIC DISTRIBUTION ==========")
cols = [
    "team_width_normalized",
    "team_length_normalized",
    "compactness_normalized",
    "defensive_line_y"
]
print(m.groupby("team")[cols].describe().round(3).to_string())

print("\n========== PLAYER COUNTS PER FRAME ==========")
print(
    m.groupby("team")["player_count"]
    .describe()
    .round(2)
    .to_string()
)

print("\n========== EXTREME WIDTH FRAMES ==========")
for team, group in m.groupby("team"):
    print(f"\n{team}")
    print(
        group.nlargest(5, "team_width_normalized")[
            ["frame", "player_count", "team_width_normalized",
             "team_length_normalized", "compactness_normalized"]
        ].to_string(index=False)
    )

print("\n========== VALIDATION FLAGS ==========")
print("Coordinates outside video width:", 
      ((t["foot_x"] < 0) | (t["foot_x"] > 1920)).sum())
print("Coordinates outside video height:",
      ((t["foot_y"] < 0) | (t["foot_y"] > 1080)).sum())
print("Metric values outside 0-1:",
      ((m[cols] < 0) | (m[cols] > 1)).sum().sum())

print("\nValidation report complete.")
