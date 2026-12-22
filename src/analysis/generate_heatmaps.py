from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "outputs/metrics/player_pitch_positions_experimental.csv"
OUTPUT = ROOT / "outputs/plots/experimental_heatmaps"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

df = df[df["inside_pitch_estimate"] == True].copy()

teams = pd.read_csv(
    ROOT / "outputs/metrics/tactical_team_classification.csv"
)

team_map = dict(zip(teams["track_id"], teams["team"]))
df["team"] = df["track_id"].map(team_map)

team_names = ["Team A - White", "Team B - Gold"]

for team in team_names:
    subset = df[df["team"] == team]

    if subset.empty:
        continue

    plt.figure(figsize=(12, 7))

    plt.hist2d(
        subset["pitch_x_metres_experimental"],
        subset["pitch_y_metres_experimental"],
        bins=[25, 25],
        range=[[0, 68], [0, 105]],
        cmap="hot",
        cmin=1
    )

    plt.xlim(0, 68)
    plt.ylim(105, 0)
    plt.colorbar(label="Player detection frequency")
    plt.xlabel("Pitch width (experimental metres)")
    plt.ylabel("Pitch length (experimental metres)")
    plt.title(f"{team} - Experimental Position Heatmap")

    safe_name = team.lower().replace(" ", "_").replace("-", "")
    path = OUTPUT / f"{safe_name}_heatmap.png"

    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()

    print("Saved:", path)

print("\nEXPERIMENTAL HEATMAPS GENERATED")
