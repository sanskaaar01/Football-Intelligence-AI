# Football Intelligence AI

An end-to-end computer vision project for football player, ball, and referee detection using YOLO26.

## Current Progress

- Dataset auditing and validation
- Image resolution analysis
- Duplicate image detection
- Dataset preparation and cleaning
- YOLO26n model training
- Model evaluation and prediction

## Dataset

Soccana football detection dataset:
- 3,491 training images
- 388 validation images
- 1,038 test images

Classes:
- Player
- Ball
- Referee

## Model Performance

| Metric | Score |
|---|---:|
| Precision | 86.5% |
| Recall | 75.8% |
| mAP50 | 80.3% |
| mAP50-95 | 48.5% |

## Tech Stack

Python, PyTorch, Ultralytics YOLO26, OpenCV, Pandas, NumPy.

## Project Status

Currently developing the detection pipeline, with tracking and football match analysis planned next.
