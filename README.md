# Football Intelligence AI ⚽

An end-to-end computer vision project for football match footage using **YOLO26n**, **ByteTrack**, OpenCV and Streamlit. It detects players, referees and the ball, tracks objects across video frames, and explores team-level movement and tactical shape.

> **Status:** Research prototype. Detection, tracking and experimental team/tactical analytics are implemented. This is not yet a complete professional match-analysis system.

## Features

- Detects players, referees and the ball.
- Trains and evaluates YOLO26n football detection models.
- Tracks detected objects across frames with ByteTrack.
- Exports annotated videos and frame-level tracking CSV files.
- Performs experimental jersey-colour team classification.
- Calculates team-shape metrics: width, length, centroid and compactness.
- Generates experimental player-position heatmaps.
- Provides Streamlit dashboards for reviewing outputs and processing authorised video URLs.

## System workflow

```text
Authorised match video
        |
        v
   Video ingestion
        |
        v
  YOLO26n detection
(player / referee / ball)
        |
        v
  ByteTrack tracking
        |
   +----+----+
   |         |
   v         v
Video      Tracking
output       CSV
               |
               v
       Team classification
               |
               v
       Tactical analytics
          /         \
         v           v
    Team metrics   Heatmaps
          \         /
           v       v
         Streamlit review
```

## Models and evaluation

Two YOLO26n experiments were completed.

### Baseline model

- Dataset: Roboflow football-players-detection.
- Split: 298 training, 49 validation and 25 test images (372 total).
- Classes: ball, goalkeeper, player, referee.
- Training: 50 epochs, image size 512, batch size 4.
- Best checkpoint: `experiments/baseline_yolo26n/weights/best.pt`.

| Metric | Validation score |
|---|---:|
| Precision | 0.8763 |
| Recall | 0.5396 |
| mAP@50 | 0.5966 |
| mAP@50–95 | 0.3491 |

### Soccana model

- Source: [Soccana Player and Ball Detection v1](https://huggingface.co/datasets/Adit-jain/Soccana_player_ball_detection_v1).
- Extracted source data: 8,677 training and 2,996 test images.
- Curated split used in this project: 3,491 training, 388 validation and 1,038 test images.
- Classes: Player, Ball, Referee.
- Training: 50 epochs, image size 640, batch size 2.
- Best checkpoint: `experiments/soccana_yolo26n_640/weights/best.pt`.

| Metric | Validation score |
|---|---:|
| Precision | 0.8654 |
| Recall | 0.7580 |
| mAP@50 | 0.8026 |
| mAP@50–95 | 0.4849 |

Per-class validation mAP@50:

| Class | mAP@50 |
|---|---:|
| Player | 0.956 |
| Ball | 0.582 |
| Referee | 0.870 |

Ball detection is the weakest class in this experiment.

## Tracking and tactical analysis

A 30-second, 750-frame tactical video was processed using the Soccana model and ByteTrack.

| Output | Result |
|---|---:|
| Frames processed | 750 |
| Total detections recorded | 18,702 |
| Tracker IDs observed | 122 |
| Player detections | 17,024 |
| Referee detections | 1,520 |
| Ball detections | 158 |

Team-colour classification and team-shape analysis were also run on this sample. These results are experimental and use image-space coordinates and heuristic jersey-colour classification.

Example local outputs:

- `outputs/tracking/tactical_match/tactical_match_tracked.mp4`
- `outputs/tracking/tactical_match/tactical_match_team_labels.mp4`
- `outputs/tracking/tactical_match/tactical_match_tracking_data.csv`
- `outputs/metrics/tactical_team_classification.csv`
- `outputs/metrics/tactical_metrics.csv`
- `outputs/plots/experimental_heatmaps/`

Generated media and metrics are local outputs and may not be included in the Git repository.

## Repository structure

```text
Football-Intelligence-AI/
├── configs/                 # Training configurations
├── data/
│   ├── raw/                 # Source datasets and videos (local)
│   ├── processed/           # Prepared datasets (local)
│   └── labels/
├── src/
│   ├── analysis/            # Team and tactical analysis
│   ├── dashboard/           # Streamlit applications
│   ├── detection/           # Dataset tools, training and prediction
│   ├── pipeline/            # Match processing pipeline
│   └── tracking/            # ByteTrack workflows
├── experiments/             # Training runs and checkpoints (local)
├── outputs/                 # Videos, metrics and plots (local)
├── reports/
├── .gitignore
└── README.md
```

## Setup

### 1. Clone

```bash
git clone https://github.com/sanskaaar01/Football-Intelligence-AI.git
cd Football-Intelligence-AI
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. Install dependencies

```bash
pip install ultralytics streamlit opencv-python pandas numpy pyyaml matplotlib plotly yt-dlp
```

Install a PyTorch build suitable for your hardware and CUDA setup using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). A CUDA-enabled GPU is optional, but CPU inference may be slower.

### 4. Obtain datasets and model weights

Datasets, trained checkpoints, raw videos and generated outputs are excluded from this Git repository because of size and/or licensing considerations.

- Download the original [Soccana dataset](https://huggingface.co/datasets/Adit-jain/Soccana_player_ball_detection_v1). Review its licence and terms before using or redistributing it.
- Prepare the dataset using scripts in `src/detection/` and update paths in `configs/`.
- Obtain or train the required YOLO26n checkpoint. The tracking and dashboard workflows expect `experiments/soccana_yolo26n_640/weights/best.pt` unless their code/configuration is changed.
- The baseline checkpoint, when available locally, is `experiments/baseline_yolo26n/weights/best.pt`.

The original download is not the same as the curated split used for the reported Soccana experiment. Re-run the project preparation workflow before expecting matching results.

## Run the applications

Run commands from the repository root with the virtual environment activated.

### Tactical dashboard

```bash
python -m streamlit run src/dashboard/final_app.py
```

### Match video processing dashboard

```bash
python -m streamlit run src/dashboard/match_analyzer_app.py
```

The match-processing workflow accepts a video URL and runs detection/tracking to produce an annotated video and tracking CSV. Only process footage you own or are authorised to download and use. Follow the source platform's terms and applicable copyright rules.

## Train the model

Check `configs/soccana.yaml` and confirm its dataset path points to your prepared dataset. Then run:

```bash
python src/detection/train.py
```

Training time and memory requirements depend on hardware, image size, batch size and dataset. The reported Soccana experiment used an NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM.

## Limitations

- Ball detection is weaker than player detection in the reported validation results.
- ByteTrack IDs may fragment or switch; a tracker ID does not prove unique real-world player identity.
- Jersey-colour team assignment is heuristic and affected by lighting, occlusion, camera angle and tracking errors.
- Tactical metrics and heatmaps are image-space estimates, not calibrated pitch coordinates or physical distances.
- The attempted pitch homography was not validated and must not be treated as reliable pitch calibration.
- The current pipeline does not reliably identify named players or shirt numbers, or provide validated pass, shot, possession or event detection.
- Results depend on camera angle, video quality, occlusion and model settings.

## Reproducibility and version control

Git tracks source code, configuration and documentation. Large datasets, model checkpoints, raw match footage, generated videos and most generated outputs are excluded by `.gitignore`. Obtain data according to its licence and access conditions. Do not commit credentials, private tokens or footage you are not authorised to share.

## Tech stack

Python · PyTorch · Ultralytics YOLO26n · ByteTrack · OpenCV · Pandas · NumPy · Streamlit · Matplotlib · Plotly · yt-dlp

## Author

**Sanskar Bhosle**

- GitHub: [@sanskaaar01](https://github.com/sanskaaar01)
- Repository: [Football Intelligence AI](https://github.com/sanskaaar01/Football-Intelligence-AI)

---

*Built as an applied computer-vision and sports-analytics engineering project.*
