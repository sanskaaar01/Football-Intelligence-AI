from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path.cwd()

tracking_path = root / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
teams_path = root / "outputs/metrics/tactical_team_classification.csv"

out_dir = root / "outputs/plots/team_validation"
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(tracking_path)
teams = pd.read_csv(teams_path)

team_map = dict(zip(teams["track_id"], teams["team"]))

df = df[df["class_name"] == "Player"].copy()
df["team"] = df["track_id"].map(team_map)

df = df[df["team"].isin(["Team A - White", "Team B - Gold"])]

frames = [100, 375, 650]

fig, axes = plt.subplots(1, 3, figsize=(18, 7))

colors = {
    "Team A - White": "blue",
    "Team B - Gold": "orange"
}

for ax, frame in zip(axes, frames):
    frame_data = df[df["frame"] == frame]

    for team, color in colors.items():
        subset = frame_data[frame_data["team"] == team]

        ax.scatter(
            subset["foot_x"],
            subset["foot_y"],
            c=color,
            s=65,
            label=team,
            edgecolors="black"
        )

        for _, row in subset.iterrows():
            ax.annotate(
                str(int(row["track_id"])),
                (row["foot_x"], row["foot_y"]),
                fontsize=7,
                xytext=(3, 3),
                textcoords="offset points"
            )

    ax.set_xlim(0, 1920)
    ax.set_ylim(1080, 0)
    ax.set_title(f"Frame {frame} ({frame / 25:.1f}s)")
    ax.set_xlabel("Image X")
    ax.set_ylabel("Image Y")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

fig.suptitle("Football Team Position Validation", fontsize=16)
plt.tight_layout()

output = out_dir / "team_position_validation.png"
plt.savefig(output, dpi=160, bbox_inches="tight")
plt.close()

print("Saved diagnostic image:", output)

print("\nTEAM ASSIGNMENT COUNTS")
print(teams["team"].value_counts().to_string())

print("\nTRACKS WITH FEWER THAN 50 DETECTIONS")
print("This is a separate tracking-quality check; it does not prove ID switches.")
print("Diagnostic image generated successfully.")
