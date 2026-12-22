from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "outputs" / "metrics" / "soccana_resolution_class_analysis.csv"
OUTPUT = ROOT / "outputs" / "metrics" / "ball_resolution_report.csv"


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Dataset analysis not found: {INPUT}")

    df = pd.read_csv(INPUT)

    print("\n" + "=" * 65)
    print("FOOTBALL INTELLIGENCE AI - BALL DATA ANALYSIS")
    print("=" * 65)

    report = (
        df.groupby(["split", "resolution_group"])
        .agg(
            images=("filename", "count"),
            ball_images=("Ball", lambda x: (x > 0).sum()),
            total_balls=("Ball", "sum"),
            average_balls=("Ball", "mean")
        )
        .reset_index()
    )

    report["ball_image_percentage"] = (
        report["ball_images"] / report["images"] * 100
    ).round(2)

    print("\nBALL ANNOTATIONS BY RESOLUTION")
    print(report.to_string(index=False))

    print("\nTOTAL BALL ANNOTATIONS BY SPLIT")
    print(df.groupby("split")["Ball"].sum().to_string())

    print("\nIMAGES WITHOUT BALL ANNOTATIONS")
    no_ball = df[df["Ball"] == 0]
    print(no_ball.groupby(["split", "resolution_group"]).size().to_string())

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT, index=False)

    print("\nAnalysis saved successfully:")
    print(OUTPUT)


if __name__ == "__main__":
    main()
