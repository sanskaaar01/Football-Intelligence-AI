from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

tracking = pd.read_csv(
    ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
)
quality = pd.read_csv(
    ROOT / "outputs/metrics/player_track_quality_report.csv"
)
teams = pd.read_csv(
    ROOT / "outputs/metrics/tactical_team_classification.csv"
)

# Keep reliable track candidates
reliable_ids = set(
    quality.loc[
        quality["quality_status"] == "Reliable candidate",
        "track_id"
    ].astype(int)
)

players = tracking[
    tracking["class_name"].astype(str).str.lower().str.contains("player")
].copy()

players["track_id"] = pd.to_numeric(players["track_id"], errors="coerce")
players["frame"] = pd.to_numeric(players["frame"], errors="coerce")

players = players[players["track_id"].isin(reliable_ids)].copy()

lookup = teams[["track_id", "team"]].drop_duplicates("track_id")
players = players.merge(lookup, on="track_id", how="left")

players["x"] = (players["x1"] + players["x2"]) / 2 / 1920
players["y"] = players["y2"] / 1080

players = players.dropna(subset=["x", "y", "team"])

frames_to_check = [100, 375, 650]

fig, axes = plt.subplots(1, 3, figsize=(19, 8))

for ax, frame_no in zip(axes, frames_to_check):
    current = players[players["frame"] == frame_no].copy()

    for team, color in [
        ("Team A - White", "blue"),
        ("Team B - Gold", "orange")
    ]:
        group = current[current["team"] == team]

        ax.scatter(
            group["x"],
            group["y"],
            s=100,
            color=color,
            edgecolors="black",
            label=team,
            zorder=3
        )

        for _, player in group.iterrows():
            ax.annotate(
                str(int(player["track_id"])),
                (player["x"], player["y"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8
            )

        if len(group) >= 2:
            left = group.loc[group["x"].idxmin()]
            right = group.loc[group["x"].idxmax()]

            ax.scatter(
                [left["x"], right["x"]],
                [left["y"], right["y"]],
                s=260,
                facecolors="none",
                edgecolors="red",
                linewidths=2,
                zorder=4
            )

    ax.set_title(f"Frame {frame_no}")
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_xlabel("Normalized video width")
    ax.set_ylabel("Normalized video height")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

fig.suptitle(
    "Reliable Player Position Audit - White vs Gold",
    fontsize=15
)
plt.tight_layout()

output = ROOT / "outputs/plots/team_assignment_review"
output.mkdir(parents=True, exist_ok=True)

path = output / "three_frame_position_audit.png"
plt.savefig(path, dpi=180, bbox_inches="tight")
plt.close()

print("POSITION AUDIT COMPLETE")
for frame_no in frames_to_check:
    current = players[players["frame"] == frame_no]
    print(f"\nFrame {frame_no}")
    print(current.groupby("team")["track_id"].nunique().to_string())

print("\nSaved:", path)
