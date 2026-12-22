
from pathlib import Path
from collections import Counter
import hashlib
import random
import shutil
import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "data" / "raw" / "soccana" / "V1"
OUTPUT = ROOT / "data" / "processed" / "soccana_clean"

SEED = 42
VALIDATION_RATIO = 0.10
MIN_DIMENSION = 640

CLASSES = {
    0: "Player",
    1: "Ball",
    2: "Referee"
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def image_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def valid_label(label_path):
    if not label_path.exists():
        return False

    lines = label_path.read_text(encoding="utf-8").splitlines()

    if not lines:
        return False

    for line in lines:
        parts = line.split()

        if len(parts) != 5:
            return False

        try:
            class_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]

            if class_id not in CLASSES:
                return False

            if not all(0 <= x <= 1 for x in coords):
                return False

        except ValueError:
            return False

    return True


def collect_images(split):
    image_dir = SOURCE / "images" / split
    label_dir = SOURCE / "labels" / split

    records = []

    for image_path in image_dir.rglob("*"):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in EXTENSIONS:
            continue

        label_path = label_dir / f"{image_path.stem}.txt"

        if not valid_label(label_path):
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        height, width = image.shape[:2]

        if min(width, height) < MIN_DIMENSION:
            continue

        records.append({
            "image": image_path,
            "label": label_path,
            "hash": image_hash(image_path)
        })

    return records


def remove_duplicate_records(records):
    unique = []
    seen = set()

    for record in records:
        if record["hash"] not in seen:
            seen.add(record["hash"])
            unique.append(record)

    return unique


def copy_records(records, split):
    image_output = OUTPUT / "images" / split
    label_output = OUTPUT / "labels" / split

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    for index, record in enumerate(records):
        filename = f"{split}_{index:06d}"

        shutil.copy2(
            record["image"],
            image_output / f"{filename}{record['image'].suffix.lower()}"
        )

        shutil.copy2(
            record["label"],
            label_output / f"{filename}.txt"
        )


def count_classes(records):
    counts = Counter()

    for record in records:
        for line in record["label"].read_text(
            encoding="utf-8"
        ).splitlines():

            class_id = int(line.split()[0])
            counts[CLASSES[class_id]] += 1

    return counts


def main():
    random.seed(SEED)

    print("Collecting training images...")
    train_records = collect_images("train")

    print("Collecting test images...")
    test_records = collect_images("test")

    print("\nEligible images before deduplication:")
    print("Train:", len(train_records))
    print("Test:", len(test_records))

    # Preserve test images and remove their duplicates from training.
    test_records = remove_duplicate_records(test_records)

    test_hashes = {r["hash"] for r in test_records}

    train_records = [
        r for r in train_records
        if r["hash"] not in test_hashes
    ]

    # Remove remaining duplicates within training.
    train_records = remove_duplicate_records(train_records)

    random.shuffle(train_records)

    validation_count = max(
        1,
        round(len(train_records) * VALIDATION_RATIO)
    )

    validation_records = train_records[:validation_count]
    final_train_records = train_records[validation_count:]

    if not final_train_records or not test_records:
        raise RuntimeError("Insufficient images after filtering.")

    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)

    print("\nCopying curated dataset...")

    copy_records(final_train_records, "train")
    copy_records(validation_records, "val")
    copy_records(test_records, "test")

    config = {
        "path": str(OUTPUT.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASSES
    }

    with open(OUTPUT / "data.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    print("\n========== CURATED DATASET REPORT ==========")
    print("Training images:", len(final_train_records))
    print("Validation images:", len(validation_records))
    print("Testing images:", len(test_records))

    print("\nTraining class counts:")
    print(count_classes(final_train_records))

    print("\nValidation class counts:")
    print(count_classes(validation_records))

    print("\nTest class counts:")
    print(count_classes(test_records))

    print("\nDataset saved to:")
    print(OUTPUT)

    print("\nDataset preparation completed.")


if __name__ == "__main__":
    main()
