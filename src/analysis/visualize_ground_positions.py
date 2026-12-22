from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import cv2

ROOT = Path(__file__).resolve().parents[2]

CSV = ROOT / "outputs" / "tracking" / "your_video_tracking_data.csv"
VIDEO = ROOT / "data" / "raw" / "your_video.mp4"
OUTPUT = ROOT / "outputs" / "plots"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)
players = df[df["class_name"].str.lower() == "player"].copy()

cap = cv2.VideoCapture(str(VIDEO))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

# Approximate ground-contact point
players["foot_x"] = (players["x1"] + players["x2"]) / 2
players["foot_y"] = players["y2"]

# Normalize coordinates to 0-1
players["norm_x"] = players["foot_x"] / width
players["norm_y"] = players["foot_y"] / height

# Improved occupancy heatmap
plt.figure(figsize=(12, 7))
plt.hist2d(
    players["norm_x"],
    players["norm_y"],
    bins=(60, 40),
    cmap="hot",
    cmin=1
)
plt.colorbar(label="Player observations")
plt.title("Normalized Player Ground-Position Heatmap")
plt.xlabel("Normalized pitch-view X")
plt.ylabel("Normalized pitch-view Y")
plt.xlim(0, 1)
plt.ylim(1, 0)
plt.tight_layout()

heatmap = OUTPUT / "player_ground_position_heatmap.png"
plt.savefig(heatmap, dpi=200)
plt.close()

# Improved trajectories: break lines at tracking gaps
top_ids = (
    players.groupby("track_id")["frame"]
    .count()
    .nlargest(5)
    .index
)

plt.figure(figsize=(12, 7))

for track_id in top_ids:
    track = players[players["track_id"] == track_id].copy()
    track = track.sort_values("frame")

    track["gap"] = track["frame"].diff()

    # Break lines across gaps greater than 5 frames
    track.loc[track["gap"] > 5, ["norm_x", "norm_y"]] = float("nan")

    plt.plot(
        track["norm_x"],
        track["norm_y"],
        marker=".",
        markersize=3,
        linewidth=1,
        label=f"ID {track_id}"
    )

plt.title("Player Ground-Position Trajectories")
plt.xlabel("Normalized X")
plt.ylabel("Normalized Y")
plt.xlim(0, 1)
plt.ylim(1, 0)
plt.legend()
plt.tight_layout()

trajectory = OUTPUT / "player_ground_trajectories.png"
plt.savefig(trajectory, dpi=200)
plt.close()

print("\nIMPROVED VISUALIZATIONS CREATED")
print("Video dimensions:", width, "x", height)
print("Heatmap:", heatmap)
print("Trajectories:", trajectory)
print("Players analysed:", len(players))
