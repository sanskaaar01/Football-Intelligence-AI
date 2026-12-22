from pathlib import Path
from ultralytics import YOLO
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "experiments" / "soccana_yolo26n_640" / "weights" / "best.pt"
DATA_YAML = ROOT / "data" / "processed" / "soccana_clean" / "data.yaml"
OUTPUT = ROOT / "outputs" / "metrics" / "resolution_experiment.csv"

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = YOLO(str(MODEL_PATH))
    results = []

    for image_size in [640, 960, 1280]:
        print(f"\nEvaluating image size: {image_size}")

        result = model.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=image_size,
            batch=1,
            device=0,
            workers=0,
            plots=False,
            verbose=False
        )

        for index, name in enumerate(["Player", "Ball", "Referee"]):
            results.append({
                "image_size": image_size,
                "class": name,
                "precision": float(result.box.p[index]),
                "recall": float(result.box.r[index]),
                "map50": float(result.box.ap50[index]),
                "map50_95": float(result.box.maps[index])
            })

        print("Ball mAP50:", float(result.box.ap50[1]))
        print("Ball mAP50-95:", float(result.box.maps[1]))

    df = pd.DataFrame(results)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    print("\nFINAL COMPARISON")
    print(df.to_string(index=False))
    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
