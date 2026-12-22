from pathlib import Path
import cv2
import json

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "data/raw/tactical_match.mp4"
OUT = ROOT / "outputs/calibration"
OUT.mkdir(parents=True, exist_ok=True)

FRAME_NUMBER = 250
DISPLAY_WIDTH = 1280

labels = [
    "Point 1 - Front left penalty-box corner",
    "Point 2 - Front right penalty-box corner",
    "Point 3 - Back left penalty-box corner",
    "Point 4 - Back right penalty-box corner"
]

cap = cv2.VideoCapture(str(VIDEO))
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NUMBER)
ok, frame = cap.read()
cap.release()

if not ok:
    raise RuntimeError("Could not read video frame.")

h, w = frame.shape[:2]
scale = DISPLAY_WIDTH / w
display = cv2.resize(frame, (DISPLAY_WIDTH, int(h * scale)))

points = []
current = 0
window = "Mark Four Penalty Box Corners"

def redraw():
    canvas = display.copy()

    for i, (x, y) in enumerate(points):
        cv2.circle(canvas, (int(x * scale), int(y * scale)), 8, (0, 255, 0), -1)
        cv2.putText(
            canvas, str(i + 1),
            (int(x * scale) + 12, int(y * scale) - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
        )

    message = labels[current] if current < 4 else "All points marked - press ENTER"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 45), (0, 0, 0), -1)
    cv2.putText(
        canvas, message, (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2
    )
    return canvas

def mouse(event, x, y, flags, param):
    global current

    if event == cv2.EVENT_LBUTTONDOWN and current < 4:
        original_x = x / scale
        original_y = y / scale
        points.append([original_x, original_y])
        print(f"{labels[current]}: ({original_x:.1f}, {original_y:.1f})")
        current += 1

cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(window, mouse)

print("Mark the four penalty-box corners in the requested order.")
print("Press ENTER after all four points. ESC cancels.")

while True:
    cv2.imshow(window, redraw())
    key = cv2.waitKey(20) & 0xFF

    if key == 27:
        cv2.destroyAllWindows()
        raise SystemExit("Cancelled.")

    if key == 13:
        if current == 4:
            break
        print(f"Mark all four points first. Current: {current}/4")

cv2.destroyAllWindows()

verification = frame.copy()

for i, (x, y) in enumerate(points):
    cv2.circle(verification, (int(x), int(y)), 10, (0, 255, 0), -1)
    cv2.putText(
        verification, str(i + 1), (int(x) + 12, int(y) - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2
    )

image_path = OUT / "penalty_box_landmarks.jpg"
json_path = OUT / "penalty_box_points.json"

cv2.imwrite(str(image_path), verification)

with open(json_path, "w") as f:
    json.dump({
        "frame": FRAME_NUMBER,
        "video_width": w,
        "video_height": h,
        "labels": labels,
        "image_points": points
    }, f, indent=4)

print("\nFour landmarks saved.")
print("Verification image:", image_path)
print("Coordinates:", json_path)
