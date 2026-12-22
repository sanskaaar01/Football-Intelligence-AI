from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

CSV = ROOT / "outputs" / "tracking" / "tactical_match" / "tactical_match_tracking_data.csv"
OUT = ROOT / "outputs" / "metrics" / "tactical_tracking"
PLOTS = ROOT / "outputs" / "plots" / "tactical_tracking"

OUT.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)

if df.empty:
    raise RuntimeError("Tracking CSV is empty.")

# Track-level quality metrics
track_rows = []

for (class_name, track_id), group in df.groupby(["class_name", "track_id"]):
    group = group.sort_values("frame")
    frames = group["frame"].astype(int)

    frame_gaps = frames.diff().dropna()

    first_frame = int(frames.min())
    last_frame = int(frames.max())
    observations = len(group)
    span = last_frame - first_frame + 1

    track_rows.append({
        "class_name": class_name,
        "track_id": int(track_id),
        "observations": observations,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "duration_seconds": round(span / 25.0, 2),
        "coverage_ratio": round(observations / span, 3),
        "average_confidence": round(group["confidence"].mean(), 3),
        "maximum_gap_frames": int(frame_gaps.max()) if len(frame_gaps) else 0
    })

tracks = pd.DataFrame(track_rows)

track_path = OUT / "track_quality_summary.csv"
tracks.to_csv(track_path, index=False)

# Class summary
class_summary = df.groupby("class_name").agg(
    detections=("track_id", "count"),
    unique_tracks=("track_id", "nunique"),
    average_confidence=("confidence", "mean")
).reset_index()

class_summary["average_confidence"] = class_summary["average_confidence"].round(3)

class_path = OUT / "class_tracking_summary.csv"
class_summary.to_csv(class_path, index=False)

# Frame-level detection counts
frame_summary = df.groupby(["frame", "class_name"]).size().unstack(fill_value=0)

frame_summary_path = OUT / "frame_detection_summary.csv"
frame_summary.to_csv(frame_summary_path)

# Top 15 player tracks
players = tracks[tracks["class_name"] == "Player"].copy()
top_players = players.sort_values(
    ["observations", "coverage_ratio"],
    ascending=False
).head(15)

top_path = OUT / "top_player_tracks.csv"
top_players.to_csv(top_path, index=False)

# Plot 1: Track duration distribution
plt.figure(figsize=(10, 5))

plt.hist(
    players["duration_seconds"],
    bins=20,
    edgecolor="black"
)

plt.title("Player Track Duration Distribution")
plt.xlabel("Track duration (seconds)")
plt.ylabel("Number of tracks")
plt.tight_layout()

duration_plot = PLOTS / "player_track_duration.png"
plt.savefig(duration_plot, dpi=180)
plt.close()

# Plot 2: Detections per frame
plt.figure(figsize=(11, 5))

for class_name in frame_summary.columns:
    plt.plot(
        frame_summary.index / 25.0,
        frame_summary[class_name],
        label=class_name,
        linewidth=1
    )

plt.title("Tracked Detections Over Time")
plt.xlabel("Video time (seconds)")
plt.ylabel("Detections per frame")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

frame_plot = PLOTS / "detections_over_time.png"
plt.savefig(frame_plot, dpi=180)
plt.close()

# Report
report_path = OUT / "tracking_quality_report.md"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("# Tactical Video Tracking Quality Report\n\n")
    f.write(f"- Total detections: {len(df)}\n")
    f.write(f"- Unique IDs: {df['track_id'].nunique()}\n")
    f.write(f"- Player tracks: {len(players)}\n\n")
    f.write("## Class Summary\n\n")
    f.write(class_summary.to_markdown(index=False))
    f.write("\n\n## Top Player Tracks\n\n")
    f.write(top_players.to_markdown(index=False))
    f.write("\n\n## Interpretation\n\n")
    f.write(
        "Track IDs are temporary tracker identities, not confirmed "
        "real-world player identities. Coverage ratios and gaps are "
        "diagnostic indicators, not proof of correct identity association.\n"
    )

print("\nTRACKING QUALITY AUDIT COMPLETE")

print("\nCLASS SUMMARY")
print(class_summary.to_string(index=False))

print("\nTOP 15 PLAYER TRACKS")
print(top_players.to_string(index=False))

print("\nSAVED FILES")
print(track_path)
print(class_path)
print(frame_summary_path)
print(top_path)
print(report_path)
print(duration_plot)
print(frame_plot)
