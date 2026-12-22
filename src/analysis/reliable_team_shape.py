from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

tracking = pd.read_csv(ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv")
quality = pd.read_csv(ROOT / "outputs/metrics/player_track_quality_report.csv")
teams = pd.read_csv(ROOT / "outputs/metrics/tactical_team_classification.csv")

reliable = quality[quality["quality_status"] == "Reliable candidate"]["track_id"].astype(int)

players = tracking[
    tracking["class_name"].astype(str).str.lower().str.contains("player")
].copy()

players["track_id"] = pd.to_numeric(players["track_id"], errors="coerce")
players["frame"] = pd.to_numeric(players["frame"], errors="coerce")

players = players[players["track_id"].isin(reliable)].copy()

lookup = teams[["track_id", "team"]].drop_duplicates("track_id")
players = players.merge(lookup, on="track_id", how="left")

players["x"] = (players["x1"] + players["x2"]) / 2 / 1920
players["y"] = players["y2"] / 1080

records = []

for (frame, team), group in players.groupby(["frame", "team"]):
    if len(group) < 5:
        continue

    x = group["x"].to_numpy()
    y = group["y"].to_numpy()
    cx, cy = x.mean(), y.mean()

    records.append({
        "frame": int(frame),
        "team": team,
        "player_count": len(group),
        "team_width": x.max() - x.min(),
        "team_length": y.max() - y.min(),
        "centroid_x": cx,
        "centroid_y": cy,
        "compactness": np.mean(np.sqrt((x-cx)**2 + (y-cy)**2))
    })

filtered = pd.DataFrame(records)

if filtered.empty:
    raise ValueError("Not enough reliable player detections to calculate team shape.")

filtered.to_csv(ROOT / "outputs/metrics/team_shape_reliable_only.csv", index=False)

summary = filtered.groupby("team").agg(
    average_players=("player_count", "mean"),
    average_width=("team_width", "mean"),
    average_length=("team_length", "mean"),
    average_compactness=("compactness", "mean")
).round(4)

summary.to_csv(ROOT / "outputs/metrics/team_shape_reliable_summary.csv")

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for ax, metric, title in zip(
    axes.flat,
    ["team_width", "team_length", "compactness", "centroid_y"],
    ["Team Width", "Team Length", "Compactness", "Vertical Position"]
):
    for team, group in filtered.groupby("team"):
        ax.plot(group["frame"], group[metric], label=team)
    ax.set_title(title)
    ax.set_xlabel("Frame")
    ax.grid(alpha=0.25)
    ax.legend()

plt.suptitle("Team Shape - Reliable Track Candidates Only")
plt.tight_layout()
plt.savefig(ROOT / "outputs/plots/team_shape_reliable_only.png", dpi=180)
plt.close()

print("\nRELIABLE-TRACK TEAM SHAPE")
print(summary.to_string())
print("\nFrames analysed:", filtered["frame"].nunique())
print("Saved filtered metrics and comparison chart.")
print("\nNOTE: Filtering does not prove that track identities are correct.")
