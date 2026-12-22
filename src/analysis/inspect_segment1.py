from pathlib import Path
import cv2
import numpy as np
import math

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "data" / "raw" / "your_video.mp4"
OUT = ROOT / "outputs" / "plots" / "segment1_inspection"
OUT.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)

times = [1, 3, 5, 7, 9]
frames = []

for t in times:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    success, frame = cap.read()

    if success:
        path = OUT / f"segment1_{t}s.jpg"
        cv2.imwrite(str(path), frame)

        preview = cv2.resize(frame, (640, 360))
        cv2.putText(
            preview, f"Time: {t}s",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 255), 2
        )
        frames.append(preview)

cap.release()

columns = 2
rows = math.ceil(len(frames) / columns)

sheet = np.zeros(
    (rows * 360, columns * 640, 3),
    dtype=np.uint8
)

for i, frame in enumerate(frames):
    x = (i % columns) * 640
    y = (i // columns) * 360
    sheet[y:y+360, x:x+640] = frame

contact = OUT / "segment1_contact_sheet.jpg"
cv2.imwrite(str(contact), sheet)

print("SEGMENT 1 INSPECTION COMPLETE")
print("FPS:", fps)
print("Frames extracted:", len(frames))
print("Contact sheet:", contact)
