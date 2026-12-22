
from pathlib import Path
from collections import Counter
import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "raw" / "soccana" / "V1"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def analyze_split(split):
    image_dir = DATASET / "images" / split
    records = []

    images = [
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    print(f"\nAnalyzing {split}: {len(images)} images")

    for image_path in images:
        image = cv2.imread(str(image_path))

        if image is None:
            records.append({
                "filename": image_path.name,
                "width": 0,
                "height": 0,
                "pixels": 0,
                "status": "Unreadable"
            })
            continue

        height, width = image.shape[:2]

        records.append({
            "filename": image_path.name,
            "width": width,
            "height": height,
            "pixels": width * height,
            "status": "Readable"
        })

    return records


def main():
    all_records = []

    for split in ["train", "test"]:
        records = analyze_split(split)

        for record in records:
            record["split"] = split

        all_records.extend(records)

    df = pd.DataFrame(all_records)

    output_dir = ROOT / "outputs" / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "soccana_image_inventory.csv"
    df.to_csv(output_file, index=False)

    print("\n========== IMAGE QUALITY SUMMARY ==========")

    print("\nResolution distribution:")
    print(
        df[df["status"] == "Readable"]
        .groupby(["width", "height"])
        .size()
        .sort_values(ascending=False)
        .head(15)
    )

    print("\nImage dimensions:")
    print(df[df["status"] == "Readable"][
        ["width", "height", "pixels"]
    ].describe())

    print("\nUnreadable images:", (df["status"] == "Unreadable").sum())

    print("\nImages below 320x320:")
    print(
        ((df["width"] < 320) | (df["height"] < 320)).sum()
    )

    print("\nInventory saved to:", output_file)


if __name__ == "__main__":
    main()
