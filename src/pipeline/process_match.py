from pathlib import Path
import re
import pandas as pd
from yt_dlp import YoutubeDL


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "experiments/soccana_yolo26n_640/weights/best.pt"
INPUT_DIR = ROOT / "data/raw/incoming"
OUTPUT_DIR = ROOT / "outputs/matches"


def download_video(url, progress=None):
    url = url.strip()

    if not re.match(r"^https?://(www\.)?(youtube\.com|youtu\.be)/", url):
        raise ValueError("Please provide a valid YouTube video URL.")

    INPUT_DIR.mkdir(parents=True, exist_ok=True)

    options = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "format_sort": ["res:720", "ext:mp4:m4a"],
        "merge_output_format": "mp4",
        "outtmpl": str(INPUT_DIR / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": False,
        "restrictfilenames": True,
        "remote_components": {"ejs:github"},
        "match_filter": lambda info, *, incomplete:
            "Video exceeds 90 minutes"
            if info.get("duration") and info["duration"] > 5400
            else None,
    }

    if progress:
        def hook(data):
            if data["status"] == "downloading":
                total = data.get("total_bytes") or data.get("total_bytes_estimate")
                if total:
                    progress(min(
                        100,
                        int(data.get("downloaded_bytes", 0) / total * 100)
                    ))

        options["progress_hooks"] = [hook]

    try:
        with YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
            video_id = info["id"]
            title = info.get("title", video_id)

    except Exception as exc:
        raise RuntimeError(
            f"Video download failed: {exc}. "
            "Check video availability, permissions and YouTube access."
        ) from exc

    candidates = [
        p for p in INPUT_DIR.glob(f"{video_id}.*")
        if p.suffix.lower() in [".mp4", ".mkv", ".webm"]
        and p.is_file()
    ]

    if not candidates:
        raise FileNotFoundError("Downloaded video file was not found.")

    video_path = max(candidates, key=lambda p: p.stat().st_size)

    if video_path.stat().st_size == 0:
        raise ValueError("Downloaded video is empty.")

    return video_path, title


def process_video(video_path, title, progress=None):
    # Load heavy ML/video dependencies only when processing starts.
    import cv2
    import torch
    from ultralytics import YOLO

    video_path = Path(video_path)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open downloaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if fps <= 0 or total_frames <= 0:
        raise ValueError("Video metadata is invalid.")

    match_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", video_path.stem)[:80]
    match_dir = OUTPUT_DIR / match_id
    match_dir.mkdir(parents=True, exist_ok=True)

    video_out = match_dir / f"{match_id}_tracked.mp4"
    csv_out = match_dir / f"{match_id}_tracking.csv"

    writer = cv2.VideoWriter(
        str(video_out),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create annotated output video.")

    model = YOLO(str(MODEL_PATH))
    records = []
    unique_ids = set()
    processed = 0

    try:
        results = model.track(
            source=str(video_path),
            stream=True,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=960,
            conf=0.15,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False
        )

        for result in results:
            processed += 1
            writer.write(result.plot())

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes
                ids = boxes.id.int().cpu().tolist()
                coords = boxes.xyxy.cpu().tolist()
                classes = boxes.cls.int().cpu().tolist()
                confidences = boxes.conf.cpu().tolist()

                for track_id, box, class_id, confidence in zip(
                    ids, coords, classes, confidences
                ):
                    x1, y1, x2, y2 = box
                    unique_ids.add(track_id)

                    records.append({
                        "frame": processed - 1,
                        "timestamp_seconds": (processed - 1) / fps,
                        "track_id": track_id,
                        "class_id": class_id,
                        "class_name": model.names[class_id],
                        "confidence": confidence,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "center_x": (x1 + x2) / 2,
                        "center_y": (y1 + y2) / 2,
                        "foot_x": (x1 + x2) / 2,
                        "foot_y": y2
                    })

            if progress and processed % 10 == 0:
                progress(min(1.0, processed / total_frames))

    finally:
        writer.release()

    df = pd.DataFrame(records)
    df.to_csv(csv_out, index=False)

    summary = {}

    if not df.empty:
        summary = df.groupby("class_name").agg(
            detections=("track_id", "count"),
            unique_ids=("track_id", "nunique"),
            avg_confidence=("confidence", "mean")
        ).round(3).to_dict("index")

    return {
        "title": title,
        "video": str(video_out),
        "csv": str(csv_out),
        "frames": processed,
        "detections": len(df),
        "unique_ids": len(unique_ids),
        "fps": fps,
        "width": width,
        "height": height,
        "summary": summary,
        "folder": str(match_dir)
    }
