from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

VIDEO = ROOT / "outputs" / "tracking" / "tactical_match" / "tactical_match_tracked.mp4"
OUTPUT = ROOT / "outputs" / "plots" / "tactical_tracking"
OUTPUT.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Cannot open tracked video.")

fps = cap.get(cv2.CAP_PROP_FPS)
samples = [2, 7, 12, 17, 22, 27]
tiles = []

for seconds in samples:
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    success, frame = cap.read()

    if not success:
        continue

    frame = cv2.resize(frame, (640, 360))

    cv2.putText(
        frame,
        f"TRACKING IDs - {seconds}s",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    tiles.append(frame)

cap.release()

if not tiles:
    raise RuntimeError("No frames extracted.")

while len(tiles) < 6:
    tiles.append(np.zeros_like(tiles[0]))

sheet = np.vstack([
    np.hstack(tiles[:2]),
    np.hstack(tiles[2:4]),
    np.hstack(tiles[4:6])
])

path = OUTPUT / "tracking_id_validation.jpg"
cv2.imwrite(str(path), sheet)

print("TRACKING ID CONTACT SHEET CREATED")
print(path)
