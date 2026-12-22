from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "data" / "raw" / "your_video.mp4"
OUT = ROOT / "outputs" / "metrics"
PLOTS = ROOT / "outputs" / "plots"

OUT.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

fps = cap.get(cv2.CAP_PROP_FPS)
orb = cv2.ORB_create(nfeatures=2000)

matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

previous_gray = None
previous_time = None
results = []

# Sample at approximately 5 frames per second.
step = max(1, round(fps / 5))

for frame_no in range(int(3 * fps), int(7 * fps), step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    success, frame = cap.read()

    if not success:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (640, 360))

    keypoints, descriptors = orb.detectAndCompute(gray, None)
    timestamp = frame_no / fps

    if previous_gray is not None and descriptors is not None and previous_desc is not None:
        if len(descriptors) >= 2 and len(previous_desc) >= 2:
            matches = matcher.knnMatch(
                previous_desc, descriptors, k=2
            )

            good = [
                m for pair in matches
                if len(pair) == 2
                for m, n in [pair]
                if m.distance < 0.75 * n.distance
            ]

            if len(good) >= 8:
                src = np.float32([
                    previous_kp[m.queryIdx].pt for m in good
                ]).reshape(-1, 1, 2)

                dst = np.float32([
                    keypoints[m.trainIdx].pt for m in good
                ]).reshape(-1, 1, 2)

                H, mask = cv2.findHomography(
                    src, dst, cv2.RANSAC, 4.0
                )

                if H is not None and mask is not None:
                    inliers = int(mask.sum())
                    ratio = inliers / len(good)

                    center = np.array(
                        [[[320.0, 180.0]]], dtype=np.float32
                    )

                    moved = cv2.perspectiveTransform(center, H)[0, 0]

                    dx = float(moved[0] - 320)
                    dy = float(moved[1] - 180)

                    scale = float(np.sqrt(abs(np.linalg.det(H[:2, :2]))))

                    results.append({
                        "timestamp_seconds": timestamp,
                        "matches": len(good),
                        "inliers": inliers,
                        "inlier_ratio": ratio,
                        "camera_dx_pixels": dx,
                        "camera_dy_pixels": dy,
                        "estimated_scale": scale
                    })

    previous_gray = gray
    previous_kp = keypoints
    previous_desc = descriptors
    previous_time = timestamp

cap.release()

if not results:
    raise RuntimeError(
        "Not enough reliable feature matches. "
        "We may need another camera-motion method."
    )

df = pd.DataFrame(results)

csv_path = OUT / "camera_motion_analysis.csv"
df.to_csv(csv_path, index=False)

fig, axes = plt.subplots(2, 1, figsize=(11, 7))

axes[0].plot(
    df["timestamp_seconds"],
    df["camera_dx_pixels"],
    marker="o",
    label="Horizontal motion"
)
axes[0].plot(
    df["timestamp_seconds"],
    df["camera_dy_pixels"],
    marker="o",
    label="Vertical motion"
)
axes[0].set_title("Estimated Camera Motion Between Frames")
axes[0].set_ylabel("Pixels per sampled interval")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(
    df["timestamp_seconds"],
    df["inlier_ratio"],
    marker="o"
)
axes[1].set_title("Feature Matching Inlier Ratio")
axes[1].set_xlabel("Video time (seconds)")
axes[1].set_ylabel("Inlier ratio")
axes[1].grid(True)

plt.tight_layout()

plot_path = PLOTS / "camera_motion_analysis.png"
plt.savefig(plot_path, dpi=180)
plt.close()

print("\nCAMERA MOTION ANALYSIS COMPLETE")
print("Measurements:", len(df))
print("Average inlier ratio:", round(df["inlier_ratio"].mean(), 3))
print("Average horizontal displacement:", round(df["camera_dx_pixels"].mean(), 2))
print("Average vertical displacement:", round(df["camera_dy_pixels"].mean(), 2))
print("CSV:", csv_path)
print("Graph:", plot_path)
print("\nRESULTS:")
print(df.to_string(index=False))
