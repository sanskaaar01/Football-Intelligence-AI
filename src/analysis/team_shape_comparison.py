from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

tracking_file = ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
teams_file = ROOT / "outputs/metrics/tactical_team_classification.csv"
output_dir = ROOT / "outputs/metrics"
plot_dir = ROOT / "outputs/plots"

tracking = pd.read_csv(tracking_file)
teams = pd.read_csv(teams_file)

def find_col(df, candidates, description):
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"Cannot find {description}. Available columns: {list(df.columns)}"
    )

# Identify columns
frame_col = find_col(tracking, ["frame", "frame_id"], "frame column")
id_col = find_col(tracking, ["track_id", "tracker_id", "id"], "track ID column")
class_col = find_col(tracking, ["class_name", "class", "name"], "class column")
x1_col = find_col(tracking, ["x1", "xmin", "left"], "left bounding-box coordinate")
y1_col = find_col(tracking, ["y1", "ymin", "top"], "top bounding-box coordinate")
x2_col = find_col(tracking, ["x2", "xmax", "right"], "right bounding-box coordinate")
y2_col = find_col(tracking, ["y2", "ymax", "bottom"], "bottom bounding-box coordinate")

team_id_col = find_col(teams, ["track_id", "tracker_id", "id"], "team track ID")
team_col = find_col(teams, ["team", "team_name", "assigned_team"], "team assignment")

# Keep player detections only
players = tracking[
    tracking[class_col].astype(str).str.lower().str.contains("player")
].copy()

players[id_col] = pd.to_numeric(players[id_col], errors="coerce")
players[frame_col] = pd.to_numeric(players[frame_col], errors="coerce")

# Join team assignments
team_lookup = teams[[team_id_col, team_col]].copy()
team_lookup[team_id_col] = pd.to_numeric(team_lookup[team_id_col], errors="coerce")
team_lookup = team_lookup.dropna(subset=[team_id_col]).drop_duplicates(team_id_col)

players = players.merge(
    team_lookup,
    left_on=id_col,
    right_on=team_id_col,
    how="left"
)

players = players.dropna(subset=[frame_col, id_col, team_col]).copy()

# Use bottom-centre of each bounding box as the player's ground position
players["x_norm"] = (
    (pd.to_numeric(players[x1_col], errors="coerce") +
     pd.to_numeric(players[x2_col], errors="coerce")) / 2
) / 1920

players["y_norm"] = pd.to_numeric(players[y2_col], errors="coerce") / 1080

players = players[
    players["x_norm"].between(0, 1) &
    players["y_norm"].between(0, 1)
].copy()

# Standardize team names
def standardize_team(value):
    value = str(value).lower()
    if "white" in value or "team a" in value:
        return "Team A - White"
    if "gold" in value or "team b" in value:
        return "Team B - Gold"
    return None

players["team_label"] = players[team_col].apply(standardize_team)
players = players.dropna(subset=["team_label"])

# Calculate team shape for every frame
records = []

for (frame, team), group in players.groupby([frame_col, "team_label"]):
    if len(group) < 5:
        continue

    x = group["x_norm"].to_numpy()
    y = group["y_norm"].to_numpy()

    cx = float(np.mean(x))
    cy = float(np.mean(y))

    distances = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    records.append({
        "frame": int(frame),
        "team": team,
        "player_count": len(group),
        "team_width": float(x.max() - x.min()),
        "team_length": float(y.max() - y.min()),
        "centroid_x": cx,
        "centroid_y": cy,
        "compactness": float(np.mean(distances))
    })

metrics = pd.DataFrame(records)

if metrics.empty:
    raise ValueError("No team/frame groups had at least five players.")

metrics = metrics.sort_values(["frame", "team"])

output_dir.mkdir(parents=True, exist_ok=True)
plot_dir.mkdir(parents=True, exist_ok=True)

metrics_path = output_dir / "team_shape_comparison.csv"
metrics.to_csv(metrics_path, index=False)

summary = metrics.groupby("team").agg(
    average_players=("player_count", "mean"),
    average_width=("team_width", "mean"),
    average_length=("team_length", "mean"),
    average_compactness=("compactness", "mean"),
    average_centroid_x=("centroid_x", "mean"),
    average_centroid_y=("centroid_y", "mean")
).round(4)

summary_path = output_dir / "team_shape_summary.csv"
summary.to_csv(summary_path)

# Plot comparison over the match
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
fig.suptitle("Football Intelligence AI - Team Shape Comparison", fontsize=16)

plots = [
    ("team_width", "Team Width"),
    ("team_length", "Team Length"),
    ("compactness", "Team Compactness"),
    ("centroid_y", "Average Vertical Position")
]

for ax, (column, title) in zip(axes.flat, plots):
    for team, group in metrics.groupby("team"):
        ax.plot(group["frame"], group[column], label=team, alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Normalized value")
    ax.grid(alpha=0.25)
    ax.legend()

plt.tight_layout()
chart_path = plot_dir / "team_shape_comparison.png"
plt.savefig(chart_path, dpi=180, bbox_inches="tight")
plt.close()

print("\nTEAM SHAPE COMPARISON COMPLETE")
print(f"Frames analysed: {metrics['frame'].nunique()}")
print(f"Team/frame records: {len(metrics)}")
print("\nTEAM SUMMARY")
print(summary.to_string())
print(f"\nSaved: {metrics_path}")
print(f"Saved: {summary_path}")
print(f"Saved: {chart_path}")
print("\nNOTE: Measurements are normalized image-space values, not real pitch metres.")
