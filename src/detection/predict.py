
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

# Improved Soccana-trained model
MODEL_PATH = (
    ROOT
    / "experiments"
    / "soccana_yolo26n_640"
    / "weights"
    / "best.pt"
)

# Soccana test images
SOURCE = (
    ROOT
    / "data"
    / "processed"
    / "soccana_clean"
    / "images"
    / "test"
)

# Prediction output directory
OUTPUT = ROOT / "outputs" / "predictions"


def main():
    # Check model availability
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    # Check test dataset availability
    if not SOURCE.exists():
        raise FileNotFoundError(f"Test images not found: {SOURCE}")

    print("Loading improved Soccana YOLO26n model...")
    model = YOLO(str(MODEL_PATH))

    print("Running predictions on Soccana test images...")

    model.predict(
        source=str(SOURCE),
        imgsz=640,
        conf=0.15,
        save=True,
        save_txt=True,
        save_conf=True,
        show_labels=True,
        show_conf=True,
        line_width=2,
        project=str(OUTPUT),
        name="soccana_test_predictions_640",
        exist_ok=True
    )

    print("\nPredictions completed successfully!")
    print("Results saved at:")
    print(OUTPUT / "soccana_test_predictions_640")


if __name__ == "__main__":
    main()
