from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "outputs" / "tracking" / "your_video_tracking_data.csv"
OUTPUT = ROOT / "outputs" / "metrics"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Only analyse players
players = df[df["class_name"].str.lower() == "player"].copy()

if players.empty:
    raise ValueError("No player detections found.")

# Remove duplicate ID/frame records if present
players = players.drop_duplicates(
    subset=["track_id", "frame"]
).sort_values(["track_id", "frame"])

# Calculate movement between consecutive observations
players["previous_frame"] = players.groupby("track_id")["frame"].shift()
players["previous_x"] = players.groupby("track_id")["center_x"].shift()
players["previous_y"] = players.groupby("track_id")["center_y"].shift()

players["frame_gap"] = players["frame"] - players["previous_frame"]

players["pixel_distance"] = np.sqrt(
    (players["center_x"] - players["previous_x"]) ** 2 +
    (players["center_y"] - players["previous_y"]) ** 2
)

# Video FPS from timestamp spacing (known source video: 588 frames)
# Estimate FPS from recorded timestamps.
time_diffs = players["timestamp_seconds"].diff()
fps = 1 / time_diffs[time_diffs > 0].median()

players["time_gap_seconds"] = players["frame_gap"] / fps

players["speed_pixels_per_second"] = (
    players["pixel_distance"] / players["time_gap_seconds"]
)

# Ignore large gaps for instantaneous movement estimates.
players.loc[
    players["frame_gap"] > 5,
    "speed_pixels_per_second"
] = np.nan

movement = (
    players.groupby("track_id")
    .agg(
        observations=("frame", "count"),
        first_frame=("frame", "min"),
        last_frame=("frame", "max"),
        average_x=("center_x", "mean"),
        average_y=("center_y", "mean"),
        total_pixel_distance=("pixel_distance", "sum"),
        average_speed_pixels_per_second=(
            "speed_pixels_per_second", "mean"
        ),
        maximum_speed_pixels_per_second=(
            "speed_pixels_per_second", "max"
        )
    )
    .reset_index()
)

movement["observed_duration_frames"] = (
    movement["last_frame"] - movement["first_frame"] + 1
)

movement = movement.sort_values(
    "total_pixel_distance", ascending=False
)

movement_path = OUTPUT / "player_movement_summary.csv"
positions_path = OUTPUT / "player_positions.csv"

movement.to_csv(movement_path, index=False)
players.to_csv(positions_path, index=False)

print("\nPLAYER MOVEMENT ANALYSIS COMPLETE")
print("Estimated video FPS:", round(fps, 2))
print("\nTop 10 tracks by pixel distance:")
print(movement.head(10).to_string(index=False))
print("\nSaved:")
print(movement_path)
print(positions_path)
print("\nNote: These are image-space measurements, not real-world distances.")
