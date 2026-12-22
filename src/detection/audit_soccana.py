
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "raw" / "soccana" / "V1"

CLASS_NAMES = {
    0: "Player",
    1: "Ball",
    2: "Referee"
}


def audit_split(split):
    label_dir = DATASET / "labels" / split

    class_counts = Counter()
    total_boxes = 0
    invalid_lines = 0
    empty_files = 0

    for label_file in label_dir.rglob("*.txt"):
        lines = label_file.read_text(encoding="utf-8").splitlines()

        if not lines:
            empty_files += 1

        for line in lines:
            parts = line.split()

            try:
                if len(parts) != 5:
                    raise ValueError("Incorrect YOLO format")

                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]

                if class_id not in CLASS_NAMES:
                    raise ValueError("Unknown class ID")

                if not all(0 <= x <= 1 for x in coords):
                    raise ValueError("Coordinates outside 0-1")

                class_counts[class_id] += 1
                total_boxes += 1

            except (ValueError, IndexError):
                invalid_lines += 1

    print(f"\n{'=' * 35}")
    print(f"{split.upper()} CLASS DISTRIBUTION")
    print(f"{'=' * 35}")

    for class_id, name in CLASS_NAMES.items():
        print(f"{name}: {class_counts[class_id]:,}")

    print(f"Total bounding boxes: {total_boxes:,}")
    print(f"Empty label files: {empty_files}")
    print(f"Invalid annotations: {invalid_lines}")


def main():
    audit_split("train")
    audit_split("test")


if __name__ == "__main__":
    main()
