
from pathlib import Path
import csv
import yaml
import torch
from ultralytics import YOLO


def main():

    # ==========================================
    # 1. PROJECT PATHS AND CONFIGURATION
    # ==========================================

    ROOT = Path(__file__).resolve().parents[2]

    CONFIG_PATH = ROOT / "configs" / "soccana.yaml"

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model_name = config["model"]["weights"]
    image_size = config["model"]["image_size"]

    epochs = config["training"]["epochs"]
    batch_size = config["training"]["batch_size"]
    device = config["training"]["device"]
    seed = config["training"]["seed"]
    patience = config["training"]["patience"]
    optimizer = config["training"]["optimizer"]

    dataset_path = ROOT / config["dataset"]["config"]

    output_project = ROOT / config["output"]["project"]
    output_name = config["output"]["name"]
    save_period = config["output"]["save_period"]

    # ==========================================
    # 2. GPU INFORMATION
    # ==========================================

    print("\n" + "=" * 60)
    print("FOOTBALL INTELLIGENCE AI")
    print("SOCCANA TRAINING EXPERIMENT")
    print("=" * 60)

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable.")

    print("GPU:", torch.cuda.get_device_name(0))

    # ==========================================
    # 3. DATASET VALIDATION
    # ==========================================

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {dataset_path}"
        )

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset_config = yaml.safe_load(file)

    print("\nExperiment:", config["experiment"]["name"])
    print("Model:", model_name)
    print("Dataset:", dataset_path)
    print("Classes:", dataset_config["names"])
    print("Epochs:", epochs)
    print("Batch size:", batch_size)
    print("Image size:", image_size)
    print("Device:", device)
    print("Workers: 0")

    # ==========================================
    # 4. LOAD PRETRAINED MODEL
    # ==========================================

    print("\nLoading pretrained YOLO model...")

    local_weights = ROOT / model_name

    if local_weights.exists():
        model = YOLO(str(local_weights))
    else:
        model = YOLO(model_name)

    # ==========================================
    # 5. TRAIN MODEL
    # ==========================================

    print("\nStarting Soccana training...\n")

    model.train(
        data=str(dataset_path),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        device=device,
        workers=0,
        seed=seed,
        patience=patience,
        optimizer=optimizer,
        project=str(output_project),
        name=output_name,
        save=True,
        save_period=save_period,
        plots=True,
        exist_ok=True
    )

    print("\nTraining finished.")

    # ==========================================
    # 6. LOAD BEST CHECKPOINT
    # ==========================================

    best_model_path = (
        output_project
        / output_name
        / "weights"
        / "best.pt"
    )

    if not best_model_path.exists():
        raise FileNotFoundError(
            f"Best checkpoint not found: {best_model_path}"
        )

    print("\nLoading best trained checkpoint...")

    best_model = YOLO(str(best_model_path))

    # ==========================================
    # 7. VALIDATION EVALUATION
    # ==========================================

    print("\nEvaluating model on validation dataset...")

    metrics = best_model.val(
        data=str(dataset_path),
        split="val",
        imgsz=image_size,
        batch=batch_size,
        device=device,
        workers=0,
        plots=True
    )

    # ==========================================
    # 8. SAVE EVALUATION METRICS
    # ==========================================

    metrics_dir = ROOT / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    metric_values = {
        "experiment": config["experiment"]["name"],
        "dataset": "Soccana Clean",
        "epochs": epochs,
        "image_size": image_size,
        "batch_size": batch_size,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map)
    }

    metrics_file = (
        metrics_dir / "soccana_yolo26n_metrics.csv"
    )

    with open(
        metrics_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=metric_values.keys()
        )

        writer.writeheader()
        writer.writerow(metric_values)

    # ==========================================
    # 9. FINAL RESULTS
    # ==========================================

    print("\n" + "=" * 60)
    print("SOCCANA EXPERIMENT RESULTS")
    print("=" * 60)

    for key, value in metric_values.items():
        print(f"{key}: {value}")

    print("\nBest model:", best_model_path)
    print("Metrics saved:", metrics_file)

    print("\nSOCCANA TRAINING COMPLETED!")


# ==========================================
# WINDOWS MULTIPROCESSING PROTECTION
# ==========================================

if __name__ == "__main__":
    main()
