from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "outputs" / "tracking" / "your_video_tracking_data.csv"
OUTPUT = ROOT / "outputs" / "plots"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)
players = df[df["class_name"].str.lower() == "player"].copy()

if players.empty:
    raise ValueError("No player detections found.")

# Heatmap of player centre positions
plt.figure(figsize=(12, 7))

plt.hist2d(
    players["center_x"],
    players["center_y"],
    bins=(50, 35),
    cmap="hot",
    cmin=1
)

plt.colorbar(label="Player detections")
plt.title("Football Player Position Heatmap")
plt.xlabel("Horizontal position (pixels)")
plt.ylabel("Vertical position (pixels)")
plt.gca().invert_yaxis()
plt.tight_layout()

heatmap_path = OUTPUT / "player_position_heatmap.png"
plt.savefig(heatmap_path, dpi=200)
plt.close()

# Top 5 longest observed tracks
top_ids = (
    players.groupby("track_id")["frame"]
    .count()
    .nlargest(5)
    .index
)

plt.figure(figsize=(12, 7))

for track_id in top_ids:
    track = players[players["track_id"] == track_id]
    plt.plot(
        track["center_x"],
        track["center_y"],
        marker=".",
        markersize=3,
        linewidth=1,
        label=f"Player ID {track_id}"
    )

plt.title("Player Movement Trajectories - Top 5 Tracks")
plt.xlabel("Horizontal position (pixels)")
plt.ylabel("Vertical position (pixels)")
plt.gca().invert_yaxis()
plt.legend()
plt.tight_layout()

trajectory_path = OUTPUT / "player_trajectories.png"
plt.savefig(trajectory_path, dpi=200)
plt.close()

print("\nVISUALIZATION COMPLETE")
print("Heatmap:", heatmap_path)
print("Trajectories:", trajectory_path)
