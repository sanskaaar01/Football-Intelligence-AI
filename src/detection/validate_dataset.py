
from pathlib import Path

BASE = Path("data/raw/football-players-detection")
SPLITS = ["train", "valid", "test"]

NUM_CLASSES = 4

total_files = 0
total_boxes = 0
errors = []

for split in SPLITS:
    label_dir = BASE / split / "labels"
    image_dir = BASE / split / "images"

    for label_file in label_dir.glob("*.txt"):
        total_files += 1

        for line_number, line in enumerate(
            label_file.read_text().splitlines(), start=1
        ):
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                errors.append(
                    f"{label_file.name}, line {line_number}: "
                    "Expected 5 values"
                )
                continue

            try:
                class_id = int(parts[0])
                x, y, width, height = map(float, parts[1:])
            except ValueError:
                errors.append(
                    f"{label_file.name}, line {line_number}: "
                    "Invalid numeric value"
                )
                continue

            if not 0 <= class_id < NUM_CLASSES:
                errors.append(
                    f"{label_file.name}, line {line_number}: "
                    f"Invalid class ID {class_id}"
                )

            if not all(0 <= value <= 1 for value in [x, y, width, height]):
                errors.append(
                    f"{label_file.name}, line {line_number}: "
                    "Coordinate outside [0, 1]"
                )

            if width <= 0 or height <= 0:
                errors.append(
                    f"{label_file.name}, line {line_number}: "
                    "Invalid bounding box size"
                )

            total_boxes += 1

    print(f"Checked {split} labels")

print("\n========== DATASET VALIDATION ==========")
print(f"Label files checked: {total_files}")
print(f"Bounding boxes checked: {total_boxes}")
print(f"Errors found: {len(errors)}")

for error in errors[:20]:
    print("ERROR:", error)

if len(errors) > 20:
    print(f"... and {len(errors) - 20} more errors")

print("\nVALIDATION:", "PASSED" if not errors else "FAILED")
