from pathlib import Path
import cv2
import json

ROOT = Path(__file__).resolve().parents[2]

IMAGE = ROOT / "outputs" / "plots" / "pitch_calibration_frame.jpg"
POINTS = ROOT / "outputs" / "metrics" / "pitch_reference_points.json"
OUTPUT = ROOT / "outputs" / "plots" / "pitch_reference_points_visualized.jpg"

image = cv2.imread(str(IMAGE))

with open(POINTS, "r", encoding="utf-8") as f:
    data = json.load(f)

for i, (x, y) in enumerate(data["points_pixel"], start=1):
    cv2.circle(image, (x, y), 9, (0, 0, 255), -1)
    cv2.circle(image, (x, y), 13, (255, 255, 255), 2)
    cv2.putText(
        image, f"P{i} ({x},{y})",
        (x + 12, y - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (0, 255, 255), 2
    )

cv2.imwrite(str(OUTPUT), image)

print("VISUALIZATION SAVED:", OUTPUT)
