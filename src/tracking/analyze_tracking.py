from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs" / "tracking" / "your_video_tracking_data.csv"
OUTPUT = ROOT / "outputs" / "metrics"

OUTPUT.mkdir(parents=True, exist_ok=True)

if not INPUT.exists():
    raise FileNotFoundError(f"Tracking CSV not found: {INPUT}")

df = pd.read_csv(INPUT)

if df.empty:
    raise ValueError("Tracking CSV contains no detections.")

# Summary by detected class
class_summary = (
    df.groupby("class_name")
    .agg(
        total_detections=("track_id", "count"),
        unique_track_ids=("track_id", "nunique"),
        average_confidence=("confidence", "mean")
    )
    .reset_index()
)

# Summary by individual tracking ID
track_summary = (
    df.groupby(["track_id", "class_name"])
    .agg(
        detections=("frame", "count"),
        first_frame=("frame", "min"),
        last_frame=("frame", "max"),
        average_confidence=("confidence", "mean")
    )
    .reset_index()
)

track_summary["observed_span_frames"] = (
    track_summary["last_frame"] - track_summary["first_frame"] + 1
)

track_summary["detection_coverage"] = (
    track_summary["detections"] /
    track_summary["observed_span_frames"]
)

track_summary = track_summary.sort_values(
    ["class_name", "detections"],
    ascending=[True, False]
)

# Save reports
class_path = OUTPUT / "tracking_class_summary.csv"
track_path = OUTPUT / "tracking_id_summary.csv"
report_path = OUTPUT / "tracking_quality_report.md"

class_summary.to_csv(class_path, index=False)
track_summary.to_csv(track_path, index=False)

lines = [
    "# Tracking Quality Report",
    "",
    f"- Total detections: {len(df)}",
    f"- Unique IDs: {df['track_id'].nunique()}",
    f"- Frames observed: {df['frame'].nunique()}",
    "",
    "## Class summary",
    "",
    class_summary.to_markdown(index=False, floatfmt=".3f"),
    "",
    "## Longest tracks",
    "",
    track_summary.groupby("class_name", group_keys=False)
    .head(10).to_markdown(index=False, floatfmt=".3f"),
    "",
    "## Track duration distribution",
    "",
]

for class_name, group in track_summary.groupby("class_name"):
    lines.append(f"### {class_name}")
    lines.append(f"- Track IDs: {len(group)}")
    lines.append(f"- Median detections per ID: {group['detections'].median():.1f}")
    lines.append(f"- Maximum detections per ID: {group['detections'].max()}")
    lines.append(f"- IDs with fewer than 5 detections: {(group['detections'] < 5).sum()}")
    lines.append("")

report_path.write_text("\n".join(lines), encoding="utf-8")

print("\nTRACKING QUALITY ANALYSIS COMPLETE")
print("\nCLASS SUMMARY")
print(class_summary.to_string(index=False))
print("\nTOP TRACKS")
print(track_summary.groupby("class_name", group_keys=False).head(5).to_string(index=False))
print("\nSaved reports:")
print(class_path)
print(track_path)
print(report_path)
