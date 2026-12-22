from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "data" / "raw" / "your_video.mp4"
OUT = ROOT / "outputs" / "plots"

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

fps = cap.get(cv2.CAP_PROP_FPS)
target_time = 4.8

cap.set(cv2.CAP_PROP_POS_MSEC, target_time * 1000)
success, frame = cap.read()
cap.release()

if not success:
    raise RuntimeError("Could not extract calibration frame.")

# Save original-resolution frame
path = OUT / "pitch_calibration_frame.jpg"
cv2.imwrite(str(path), frame)

print("CALIBRATION FRAME EXTRACTED")
print("Timestamp:", target_time)
print("Resolution:", frame.shape[1], "x", frame.shape[0])
print("File:", path)
