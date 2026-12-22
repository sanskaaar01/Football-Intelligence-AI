from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import math

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "data" / "raw" / "your_video.mp4"
OUT = ROOT / "outputs" / "metrics"
PLOTS = ROOT / "outputs" / "plots"

OUT.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

if not VIDEO.exists():
    raise FileNotFoundError(f"Video not found: {VIDEO}")

cap = cv2.VideoCapture(str(VIDEO))

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video FPS: {fps:.2f}")
print(f"Total frames: {total_frames}")

# Compare consecutive frame colour histograms.
# Histogram changes help identify abrupt camera cuts.
records = []
previous_hist = None
previous_gray = None

for frame_number in range(total_frames):
    success, frame = cap.read()
    if not success:
        break

    small = cv2.resize(frame, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [hsv], [0, 1], None,
        [32, 32], [0, 180, 0, 256]
    )
    cv2.normalize(hist, hist)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    if previous_hist is None:
        similarity = 1.0
        frame_difference = 0.0
    else:
        similarity = cv2.compareHist(
            previous_hist, hist,
            cv2.HISTCMP_CORREL
        )
        frame_difference = float(
            np.mean(cv2.absdiff(previous_gray, gray))
        )

    records.append({
        "frame": frame_number,
        "timestamp_seconds": frame_number / fps,
        "histogram_similarity": similarity,
        "frame_difference": frame_difference
    })

    previous_hist = hist
    previous_gray = gray

cap.release()

df = pd.DataFrame(records)

# Conservative initial cut threshold.
# These are candidate cuts, not confirmed camera changes.
df["candidate_cut"] = (
    (df["histogram_similarity"] < 0.55) &
    (df["frame_difference"] > 18)
)

# Avoid multiple cut detections within 10 frames.
cut_frames = []
last_cut = -10

for frame in df.loc[df["candidate_cut"], "frame"]:
    if frame - last_cut >= 10:
        cut_frames.append(int(frame))
        last_cut = int(frame)

boundaries = [0] + cut_frames + [len(df)]

segments = []

for i in range(len(boundaries) - 1):
    start = boundaries[i]
    end = boundaries[i + 1] - 1

    if end < start:
        continue

    segments.append({
        "segment_id": i + 1,
        "start_frame": start,
        "end_frame": end,
        "start_seconds": round(start / fps, 2),
        "end_seconds": round(end / fps, 2),
        "duration_seconds": round((end - start + 1) / fps, 2)
    })

segments_df = pd.DataFrame(segments)

metrics_path = OUT / "camera_shot_detection.csv"
segments_path = OUT / "camera_segments.csv"

df.to_csv(metrics_path, index=False)
segments_df.to_csv(segments_path, index=False)

# Extract one representative frame from each segment.
cap = cv2.VideoCapture(str(VIDEO))
thumbnails = []

for segment in segments:
    midpoint = (
        segment["start_frame"] + segment["end_frame"]
    ) // 2

    cap.set(cv2.CAP_PROP_POS_FRAMES, midpoint)
    success, frame = cap.read()

    if success:
        frame = cv2.resize(frame, (320, 180))
        cv2.putText(
            frame,
            f"Segment {segment['segment_id']} | {segment['start_seconds']}s",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )
        thumbnails.append(frame)

cap.release()

if thumbnails:
    columns = 3
    rows = math.ceil(len(thumbnails) / columns)

    sheet = np.zeros(
        (rows * 180, columns * 320, 3),
        dtype=np.uint8
    )

    for i, thumb in enumerate(thumbnails):
        y = (i // columns) * 180
        x = (i % columns) * 320
        sheet[y:y+180, x:x+320] = thumb

    contact_path = PLOTS / "camera_shot_contact_sheet.jpg"
    cv2.imwrite(str(contact_path), sheet)

print("\nCAMERA SHOT DETECTION COMPLETE")
print("Frames analysed:", len(df))
print("Candidate camera cuts:", len(cut_frames))
print("Detected segments:", len(segments))
print("\nSEGMENT SUMMARY")
print(segments_df.to_string(index=False))
print("\nSaved:")
print(metrics_path)
print(segments_path)
if thumbnails:
    print(contact_path)
