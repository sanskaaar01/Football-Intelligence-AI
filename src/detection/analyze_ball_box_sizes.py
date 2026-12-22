from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = ROOT / "data" / "processed" / "soccana_clean" / "data.yaml"
OUTPUT = ROOT / "outputs" / "metrics" / "ball_box_size_analysis.csv"

with open(DATA_YAML, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

dataset_root = Path(config["path"])
if not dataset_root.is_absolute():
    dataset_root = (ROOT / dataset_root).resolve()

rows = []

for split in ["train", "test"]:
    label_dir = dataset_root / "labels" / split
    image_dir = dataset_root / "images" / split

    for label_file in label_dir.glob("*.txt"):
        image_file = image_dir / (label_file.stem + ".jpg")

        if not image_file.exists():
            continue

        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                values = line.strip().split()

                if len(values) != 5:
                    continue

                class_id = int(float(values[0]))

                # Soccana classes: Player=0, Ball=1, Referee=2
                if class_id != 1:
                    continue

                width = float(values[3])
                height = float(values[4])

                rows.append({
                    "split": split,
                    "filename": image_file.name,
                    "box_width_normalized": width,
                    "box_height_normalized": height,
                    "box_area_normalized": width * height,
                    "box_max_dimension": max(width, height)
                })

df = pd.DataFrame(rows)

if df.empty:
    raise RuntimeError("No ball annotations found. Check dataset paths and class IDs.")

df.to_csv(OUTPUT, index=False)

print("\nBALL BOUNDING BOX SIZE ANALYSIS")
print("=" * 55)
print("Total ball boxes:", len(df))

for split, group in df.groupby("split"):
    print(f"\n{split.upper()} SET")
    print("Ball boxes:", len(group))
    print("Median normalized width:", round(group["box_width_normalized"].median(), 5))
    print("Median normalized height:", round(group["box_height_normalized"].median(), 5))
    print("Median normalized area:", round(group["box_area_normalized"].median(), 7))
    print("90th percentile area:", round(group["box_area_normalized"].quantile(0.90), 7))

print("\nSaved:", OUTPUT)
