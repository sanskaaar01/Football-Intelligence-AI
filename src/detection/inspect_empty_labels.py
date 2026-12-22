
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "raw" / "soccana" / "V1"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def inspect_split(split):
    label_dir = DATASET / "labels" / split
    image_dir = DATASET / "images" / split

    empty_labels = [
        path for path in label_dir.rglob("*.txt")
        if not path.read_text(encoding="utf-8").strip()
    ]

    print(f"\n{split.upper()} EMPTY LABEL ANALYSIS")
    print(f"Empty label files: {len(empty_labels)}")

    for label in empty_labels[:10]:
        print(f"\nLabel: {label.name}")

        matching_images = [
            image_dir / f"{label.stem}{ext}"
            for ext in IMAGE_EXTENSIONS
            if (image_dir / f"{label.stem}{ext}").exists()
        ]

        if matching_images:
            print(f"Image: {matching_images[0].name}")
        else:
            print("Matching image not found")


def main():
    inspect_split("train")
    inspect_split("test")


if __name__ == "__main__":
    main()
