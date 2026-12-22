from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "outputs" / "metrics" / "resolution_experiment.csv"
OUTPUT = ROOT / "reports" / "ball_detection_resolution_report.md"

df = pd.read_csv(INPUT)

ball = df[df["class"] == "Ball"].copy()
best = ball.loc[ball["map50"].idxmax()]

lines = [
    "# Football Intelligence AI",
    "",
    "## Ball Detection Resolution Experiment",
    "",
    "Test dataset: 1,038 images",
    "",
    "| Resolution | Precision | Recall | mAP50 | mAP50-95 |",
    "|---|---:|---:|---:|---:|"
]

for _, row in ball.iterrows():
    lines.append(
        f"| {int(row['image_size'])} | "
        f"{row['precision']:.4f} | "
        f"{row['recall']:.4f} | "
        f"{row['map50']:.4f} | "
        f"{row['map50_95']:.4f} |"
    )

lines += [
    "",
    f"## Best Resolution: {int(best['image_size'])}px",
    "",
    f"- Ball precision: {best['precision']:.4f}",
    f"- Ball recall: {best['recall']:.4f}",
    f"- Ball mAP50: {best['map50']:.4f}",
    f"- Ball mAP50-95: {best['map50_95']:.4f}",
    "",
    "## Conclusion",
    "",
    "960px produced the strongest ball detection performance "
    "among the three tested resolutions.",
    "",
    "This is an inference optimization. No model retraining was performed."
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text("\n".join(lines), encoding="utf-8")

print("Experiment report created successfully!")
print(OUTPUT)
print("\nBest resolution:", int(best["image_size"]))
