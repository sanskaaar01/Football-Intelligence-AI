from pathlib import Path
import json
import cv2
import numpy as np

root = Path.cwd()
cal_dir = root / "outputs/calibration"

with open(cal_dir / "penalty_box_points.json") as f:
    data = json.load(f)

image_points = np.array(data["image_points"], dtype=np.float32)

# Coordinates on the standard pitch.
# X: distance from left touchline (0–68 m)
# Y: distance from the near goal line (0–105 m)
pitch_points = np.array([
    [13.84, 88.5],   # Front left
    [54.16, 88.5],   # Front right
    [13.84, 105.0],  # Back left
    [54.16, 105.0]   # Back right
], dtype=np.float32)

H = cv2.getPerspectiveTransform(image_points, pitch_points)

projected = cv2.perspectiveTransform(
    image_points.reshape(-1, 1, 2), H
).reshape(-1, 2)

errors = np.linalg.norm(projected - pitch_points, axis=1)

result = {
    "frame": data["frame"],
    "video_width": data["video_width"],
    "video_height": data["video_height"],
    "pitch_width_metres": 68,
    "pitch_length_metres": 105,
    "image_points": image_points.tolist(),
    "pitch_points": pitch_points.tolist(),
    "homography": H.tolist(),
    "mean_reprojection_error_metres": float(errors.mean()),
    "max_reprojection_error_metres": float(errors.max())
}

output = cal_dir / "pitch_calibration.json"

with open(output, "w") as f:
    json.dump(result, f, indent=4)

print("\nCALIBRATION RESULT")
print("Mean reprojection error:", round(errors.mean(), 4), "m")
print("Maximum reprojection error:", round(errors.max(), 4), "m")
print("\nHomography matrix:")
print(H)
print("\nSaved:", output)
print("\nIMPORTANT: Four-point fitting error is not independent validation.")
print("Additional pitch landmarks are required to verify accuracy.")
