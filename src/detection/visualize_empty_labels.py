
from pathlib import Path
import random
import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "raw" / "soccana" / "V1"

SPLIT = "train"
SAMPLES = 12

CLASS_NAMES = {
    0: "Player",
    1: "Ball",
    2: "Referee"
}

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]


def find_image(image_dir, stem):
    for ext in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def draw_annotations(image, label_path):
    height, width = image.shape[:2]

    with open(label_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    for line in lines:
        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(parts[0])
        x_center, y_center, box_width, box_height = map(
            float, parts[1:]
        )

        x1 = int((x_center - box_width / 2) * width)
        y1 = int((y_center - box_height / 2) * height)
        x2 = int((x_center + box_width / 2) * width)
        y2 = int((y_center + box_height / 2) * height)

        color = {
            0: (0, 255, 0),
            1: (255, 0, 0),
            2: (0, 165, 255)
        }.get(class_id, (255, 255, 255))

        class_name = CLASS_NAMES.get(class_id, "Unknown")

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            image,
            class_name,
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    return image


def main():
    label_dir = DATASET / "labels" / SPLIT
    image_dir = DATASET / "images" / SPLIT

    annotated_labels = [
        path for path in label_dir.glob("*.txt")
        if path.read_text(encoding="utf-8").strip()
    ]

    if not annotated_labels:
        print("No annotated label files found.")
        return

    selected = random.sample(
        annotated_labels,
        min(SAMPLES, len(annotated_labels))
    )

    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    axes = axes.flatten()

    displayed = 0

    for ax, label_path in zip(axes, selected):
        image_path = find_image(image_dir, label_path.stem)

        if image_path is None:
            ax.set_title("Image missing")
            ax.axis("off")
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            ax.set_title("Could not read image")
            ax.axis("off")
            continue

        image = draw_annotations(image, label_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        ax.imshow(image)
        ax.set_title(label_path.stem[:30], fontsize=8)
        ax.axis("off")

        displayed += 1

    for ax in axes[len(selected):]:
        ax.axis("off")

    plt.suptitle(
        f"Soccana Annotated Training Images ({displayed} shown)",
        fontsize=15
    )

    plt.tight_layout()
    plt.show()

    print(f"\nDisplayed {displayed} annotated images.")


if __name__ == "__main__":
    main()
