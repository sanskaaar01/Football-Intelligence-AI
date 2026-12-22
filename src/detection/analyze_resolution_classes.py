
from pathlib import Path
from collections import defaultdict, Counter
import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "raw" / "soccana" / "V1"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

CLASS_NAMES = {
    0: "Player",
    1: "Ball",
    2: "Referee"
}


def main():
    results = []

    for split in ["train", "test"]:
        image_dir = DATASET / "images" / split
        label_dir = DATASET / "labels" / split

        for image_path in image_dir.rglob("*"):
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in EXTENSIONS:
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            height, width = image.shape[:2]
            label_path = label_dir / f"{image_path.stem}.txt"

            counts = Counter()

            if label_path.exists():
                for line in label_path.read_text(
                    encoding="utf-8"
                ).splitlines():

                    parts = line.split()

                    if len(parts) == 5:
                        try:
                            class_id = int(parts[0])

                            if class_id in CLASS_NAMES:
                                counts[class_id] += 1
                        except ValueError:
                            pass

            results.append({
                "split": split,
                "filename": image_path.name,
                "width": width,
                "height": height,
                "resolution": f"{width}x{height}",
                "Player": counts[0],
                "Ball": counts[1],
                "Referee": counts[2],
                "total_boxes": sum(counts.values())
            })

    df = pd.DataFrame(results)

    df["resolution_group"] = df.apply(
        lambda row: (
            "Below 320"
            if row["width"] < 320 or row["height"] < 320
            else "320 to 639"
            if row["width"] < 640 or row["height"] < 640
            else "640 or above"
        ),
        axis=1
    )

    print("\n========== RESOLUTION VS ANNOTATIONS ==========")

    summary = df.groupby("resolution_group").agg(
        images=("filename", "count"),
        players=("Player", "sum"),
        balls=("Ball", "sum"),
        referees=("Referee", "sum"),
        empty_images=("total_boxes", lambda x: (x == 0).sum())
    )

    print(summary)

    output = ROOT / "outputs" / "metrics"
    output.mkdir(parents=True, exist_ok=True)

    path = output / "soccana_resolution_class_analysis.csv"
    df.to_csv(path, index=False)

    print("\nDetailed report saved:", path)


if __name__ == "__main__":
    main()
