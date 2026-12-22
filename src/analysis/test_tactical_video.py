from pathlib import Path
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

VIDEO = ROOT / "data" / "raw" / "tactical_match.mp4"
MODEL_PATH = ROOT / "experiments" / "soccana_yolo26n_640" / "weights" / "best.pt"

OUTPUT = ROOT / "outputs" / "predictions" / "tactical_video_test"
OUTPUT.mkdir(parents=True, exist_ok=True)

if not VIDEO.exists():
    raise FileNotFoundError(VIDEO)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

model = YOLO(str(MODEL_PATH))

sample_times = [2, 7, 12, 17, 22, 27]
records = []
previews = []

print("\nTESTING YOLO ON TACTICAL FOOTBALL VIDEO")

for seconds in sample_times:
    frame_number = int(seconds * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = cap.read()
    if not success:
        print("Could not read frame at:", seconds)
        continue

    results = model.predict(
        source=frame,
        imgsz=960,
        conf=0.15,
        device=0,
        verbose=False
    )

    result = results[0]
    annotated = result.plot()

    counts = {"Player": 0, "Ball": 0, "Referee": 0}

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])

            if class_name in counts:
                counts[class_name] += 1

            records.append({
                "timestamp_seconds": seconds,
                "frame": frame_number,
                "class_name": class_name,
                "confidence": confidence
            })

    output_path = OUTPUT / f"prediction_{seconds}s.jpg"
    cv2.imwrite(str(output_path), annotated)

    preview = cv2.resize(annotated, (640, 360))
    cv2.putText(
        preview,
        f"{seconds}s | P:{counts['Player']} B:{counts['Ball']} R:{counts['Referee']}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )
    previews.append(preview)

    print(
        f"{seconds}s | Players: {counts['Player']} | "
        f"Balls: {counts['Ball']} | Referees: {counts['Referee']}"
    )

cap.release()

df = pd.DataFrame(records)
csv_path = OUTPUT / "detection_test_summary.csv"
df.to_csv(csv_path, index=False)

if previews:
    import numpy as np

    sheet = np.zeros((1080, 1280, 3), dtype=np.uint8)

    for i, preview in enumerate(previews):
        x = (i % 2) * 640
        y = (i // 2) * 360
        sheet[y:y+360, x:x+640] = preview

    contact_path = OUTPUT / "tactical_detection_contact_sheet.jpg"
    cv2.imwrite(str(contact_path), sheet)

print("\nTEST COMPLETE")
print("Video frames:", total_frames)
print("Sample frames:", len(previews))
print("Detection records:", len(df))
print("CSV:", csv_path)
if previews:
    print("Contact sheet:", contact_path)
