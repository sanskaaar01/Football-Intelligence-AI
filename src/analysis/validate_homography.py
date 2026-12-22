from pathlib import Path
import json
import cv2
import numpy as np

root = Path.cwd()
cal_dir = root / "outputs/calibration"

with open(cal_dir / "pitch_calibration.json") as f:
    calibration = json.load(f)

H = np.array(calibration["homography"], dtype=np.float64)

cap = cv2.VideoCapture("data/raw/tactical_match.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 250)
ok, frame = cap.read()
cap.release()

if not ok:
    raise RuntimeError("Could not read frame.")

height, width = frame.shape[:2]
scale = 1280 / width
display = cv2.resize(frame, (1280, int(height * scale)))

points = []
labels = ["LEFT touchline x halfway line", "RIGHT touchline x halfway line"]

def mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
        points.append([x / scale, y / scale])
        print(f"{labels[len(points)-1]}: {points[-1]}")

cv2.namedWindow("Independent Calibration Test")
cv2.setMouseCallback("Independent Calibration Test", mouse)

print("\nClick the two halfway-line/touchline intersections.")
print("First LEFT, then RIGHT. Press ENTER when complete.")

while True:
    canvas = display.copy()

    for i, (x, y) in enumerate(points):
        cv2.circle(canvas, (int(x*scale), int(y*scale)), 9, (0,255,0), -1)
        cv2.putText(canvas, str(i+1), (int(x*scale)+10, int(y*scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imshow("Independent Calibration Test", canvas)
    key = cv2.waitKey(20) & 0xFF

    if key == 27:
        cv2.destroyAllWindows()
        raise SystemExit("Cancelled")

    if key == 13 and len(points) == 2:
        break

cv2.destroyAllWindows()

image_points = np.array(points, dtype=np.float32).reshape(-1, 1, 2)

projected = cv2.perspectiveTransform(image_points, H).reshape(-1, 2)

expected = [(0, 52.5), (68, 52.5)]

print("\nINDEPENDENT VALIDATION")
print("-" * 55)

for i, actual in enumerate(projected):
    target = np.array(expected[i])
    error = np.linalg.norm(actual - target)

    print(f"\n{labels[i]}")
    print(f"Predicted pitch position: X={actual[0]:.2f}, Y={actual[1]:.2f}")
    print(f"Expected pitch position:  X={target[0]:.2f}, Y={target[1]:.2f}")
    print(f"Position error: {error:.2f} metres")

print("\nValidation complete. These are independent landmark errors.")
