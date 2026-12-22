from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "data" / "raw" / "your_video.mp4"
OUTPUT = ROOT / "outputs" / "plots" / "calibration_frames"
OUTPUT.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Could not open football video.")

total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

for fraction in [0.25, 0.50, 0.75]:
    frame_number = int(total * fraction)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()

    if success:
        path = OUTPUT / f"calibration_frame_{frame_number}.jpg"
        cv2.imwrite(str(path), frame)
        print("Saved:", path)

cap.release()
print("\nUpload the extracted frames here.")
