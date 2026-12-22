
from pathlib import Path
import cv2
import random

BASE = Path("data/raw/football-players-detection")
IMAGE_DIR = BASE / "train" / "images"
LABEL_DIR = BASE / "train" / "labels"

CLASS_NAMES = {
    0: "Ball",
    1: "Goalkeeper",
    2: "Player",
    3: "Referee"
}

images = list(IMAGE_DIR.glob("*.jpg"))

random.seed(42)
selected_images = random.sample(images, min(5, len(images)))

for image_path in selected_images:
    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path)
        continue

    height, width = image.shape[:2]
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if label_path.exists():
        for line in label_path.read_text().splitlines():
            values = line.split()

            if len(values) != 5:
                continue

            class_id = int(values[0])
            x, y, w, h = map(float, values[1:])

            x1 = int((x - w / 2) * width)
            y1 = int((y - h / 2) * height)
            x2 = int((x + w / 2) * width)
            y2 = int((y + h / 2) * height)

            cv2.rectangle(
                image, (x1, y1), (x2, y2), (0, 255, 0), 2
            )

            name = CLASS_NAMES.get(class_id, "Unknown")

            cv2.putText(
                image, name, (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 0), 2
            )

    cv2.imshow("Football Dataset Annotations", image)
    print("Viewing:", image_path.name)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("Visual inspection completed.")
