
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT
    / "experiments"
    / "baseline_yolo26n"
    / "weights"
    / "best.pt"
)

SOURCE = (
    ROOT
    / "data"
    / "raw"
    / "football-players-detection"
    / "valid"
    / "images"
)

OUTPUT = ROOT / "outputs" / "predictions"


def main():
    print("Loading trained Football Intelligence AI model...")

    model = YOLO(str(MODEL_PATH))

    print("Generating predictions at 640x640 resolution...")

    model.predict(
        source=str(SOURCE),
        imgsz=640,
        conf=0.15,
        save=True,
        save_txt=True,
        save_conf=True,
        show_labels=False,
        show_conf=False,
        line_width=2,
        project=str(OUTPUT),
        name="predictions_640",
        exist_ok=True
    )

    print("\nPredictions generated successfully!")
    print("Check:", OUTPUT / "predictions_640")


if __name__ == "__main__":
    main()
