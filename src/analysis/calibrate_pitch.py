from pathlib import Path
import cv2
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "data/raw/tactical_match.mp4"
OUT = ROOT / "outputs/calibration"
OUT.mkdir(parents=True, exist_ok=True)

FRAME_NUMBER = 250
DISPLAY_WIDTH = 1280

# Real coordinates:
# X = across pitch width (0 to 68 m)
# Y = along pitch length, starting at the visible goal end (0 to 105 m)
LANDMARKS = [
    ("LEFTMOST circle point", 24.85, 52.5),
    ("RIGHTMOST circle point", 43.15, 52.5),
    ("TOPMOST circle point", 34.0, 43.35),
    ("BOTTOMMOST circle point", 34.0, 61.65),
    ("CENTRE SPOT / halfway-line intersection", 34.0, 52.5),
]

if not VIDEO.exists():
    raise FileNotFoundError(f"Video not found: {VIDEO}")

cap = cv2.VideoCapture(str(VIDEO))
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NUMBER)
ok, original = cap.read()
cap.release()

if not ok:
    raise RuntimeError("Could not read frame 250.")

height, width = original.shape[:2]
scale = DISPLAY_WIDTH / width
display = cv2.resize(
    original,
    (DISPLAY_WIDTH, int(height * scale))
)

selected = []
current = 0
window = "Guided Centre Circle Calibration"

def draw_instructions():
    canvas = display.copy()

    for i, (name, _, _) in enumerate(LANDMARKS):
        if i < len(selected):
            x, y = selected[i]
            cv2.circle(
                canvas,
                (int(x * scale), int(y * scale)),
                7, (0, 255, 0), -1
            )
            cv2.putText(
                canvas, str(i + 1),
                (int(x * scale) + 10, int(y * scale) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0), 2
            )

    if current < len(LANDMARKS):
        name = LANDMARKS[current][0]
        message = f"CLICK {current + 1}/5: {name}"
    else:
        message = "All points selected. Press ENTER to calculate."

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 48), (0, 0, 0), -1)
    cv2.putText(
        canvas, message, (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75,
        (0, 255, 255), 2
    )
    return canvas

def mouse_callback(event, x, y, flags, param):
    global current

    if event == cv2.EVENT_LBUTTONDOWN and current < len(LANDMARKS):
        original_x = x / scale
        original_y = y / scale

        selected.append([original_x, original_y])
        print(
            f"Selected {current + 1}/5: {LANDMARKS[current][0]} "
            f"at ({original_x:.1f}, {original_y:.1f})"
        )
        current += 1

cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(window, mouse_callback)

print("\nCENTRE CIRCLE CALIBRATION")
print("Frame:", FRAME_NUMBER)
print("Select the five landmarks in the requested order.")
print("Click the actual painted circle boundary for points 1-4.")
print("For point 5, click the centre spot at the halfway-line intersection.")
print("Press ENTER after all five points. ESC cancels.\n")

while True:
    cv2.imshow(window, draw_instructions())
    key = cv2.waitKey(20) & 0xFF

    if key == 27:
        cv2.destroyAllWindows()
        raise SystemExit("Calibration cancelled.")

    if key == 13:
        if current == len(LANDMARKS):
            break
        print(f"Please select all five points. Selected: {current}/5")

cv2.destroyAllWindows()

image_points = np.array(selected, dtype=np.float32)
pitch_points = np.array(
    [[x, y] for _, x, y in LANDMARKS],
    dtype=np.float32
)

# Estimate image-to-pitch transformation.
H, _ = cv2.findHomography(image_points, pitch_points, 0)

if H is None:
    raise RuntimeError("Homography calculation failed.")

projected = cv2.perspectiveTransform(
    image_points.reshape(-1, 1, 2), H
).reshape(-1, 2)

errors = np.linalg.norm(projected - pitch_points, axis=1)

calibration = {
    "frame": FRAME_NUMBER,
    "video_width": width,
    "video_height": height,
    "pitch_width_metres": 68,
    "pitch_length_metres": 105,
    "coordinate_convention": {
        "x": "Across pitch width, 0 to 68 metres",
        "y": "Along pitch length, visible goal end is 0 metres"
    },
    "landmark_names": [p[0] for p in LANDMARKS],
    "image_points": image_points.tolist(),
    "pitch_points": pitch_points.tolist(),
    "homography": H.tolist(),
    "mean_reprojection_error_metres": float(errors.mean()),
    "max_reprojection_error_metres": float(errors.max())
}

json_path = OUT / "pitch_calibration.json"
with open(json_path, "w") as f:
    json.dump(calibration, f, indent=4)

verification = original.copy()

for i, (x, y) in enumerate(image_points):
    px, py = int(x), int(y)
    cv2.circle(verification, (px, py), 10, (0, 255, 0), -1)
    cv2.putText(
        verification, str(i + 1), (px + 12, py - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2
    )

image_path = OUT / "centre_circle_calibration.jpg"
cv2.imwrite(str(image_path), verification)

print("\nCALIBRATION RESULT")
print("Landmarks:", len(selected))
print("Mean reprojection error:", round(errors.mean(), 4), "metres")
print("Maximum reprojection error:", round(errors.max(), 4), "metres")
print("\nHomography:")
print(H)
print("\nSaved:", json_path)
print("Verification image:", image_path)
