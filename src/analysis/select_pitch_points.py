from pathlib import Path
import cv2
import json

ROOT = Path(__file__).resolve().parents[2]
IMAGE = ROOT / "outputs" / "plots" / "pitch_calibration_frame.jpg"
OUTPUT = ROOT / "outputs" / "metrics"
OUTPUT.mkdir(parents=True, exist_ok=True)

if not IMAGE.exists():
    raise FileNotFoundError(f"Calibration frame not found: {IMAGE}")

image = cv2.imread(str(IMAGE))

if image is None:
    raise RuntimeError("Could not read calibration image.")

points = []
display = image.copy()

def mouse_callback(event, x, y, flags, param):
    global display

    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([int(x), int(y)])

        cv2.circle(display, (x, y), 7, (0, 0, 255), -1)
        cv2.putText(
            display,
            str(len(points)),
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.imshow("Pitch Reference Point Selection", display)

window = "Pitch Reference Point Selection"
cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window, 1280, 720)
cv2.setMouseCallback(window, mouse_callback)

print("\nCLICK FOUR PITCH REFERENCE POINTS.")
print("Choose visible intersections of painted pitch lines.")
print("Do not click players, shadows, goalposts or advertising boards.")
print("Press R to reset, ENTER to finish, ESC to cancel.")

while True:
    cv2.imshow(window, display)
    key = cv2.waitKey(20) & 0xFF

    if key == ord("r"):
        points.clear()
        display = image.copy()
        print("Selection reset.")

    elif key == 13:
        if len(points) == 4:
            break
        print(f"Please select exactly 4 points. Current: {len(points)}")

    elif key == 27:
        points.clear()
        break

cv2.destroyAllWindows()

if len(points) != 4:
    print("Selection cancelled. No points saved.")
    raise SystemExit

result = {
    "image": str(IMAGE),
    "image_width": int(image.shape[1]),
    "image_height": int(image.shape[0]),
    "points_pixel": points,
    "note": "Point order must be confirmed before homography calibration."
}

output_path = OUTPUT / "pitch_reference_points.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=4)

print("\nREFERENCE POINTS SAVED")
print(json.dumps(result, indent=4))
print("File:", output_path)
