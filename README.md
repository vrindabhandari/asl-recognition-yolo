# ASL Alphabet Recognition with YOLO26

Real-time American Sign Language alphabet recognition built with YOLO26 — the most recent NMS-free detector in the Ultralytics YOLO family — fine-tuned on a public ASL dataset and evaluated on author-captured webcam imagery. Final project for CMSC426 (Computer Vision), University of Maryland.

📄 **[Read the paper](./paper.pdf)**

## Overview

The system detects and classifies the 26 static ASL alphabet letters from a live webcam feed using YOLO26's single-stage, NMS-free architecture. We trained on the Roboflow ASL dataset and evaluated on out-of-distribution webcam imagery captured by the authors. Comparing three model configurations, our best (YOLO26-medium, 60 epochs) reached **41.62%** test accuracy with **73.01%** mean prediction confidence, while the nano variant ran roughly **10× faster** at the cost of accuracy.

## Tech Stack

- **YOLO26** (Ultralytics) — latest NMS-free single-stage object detector, with the MuSGD optimizer for improved convergence stability
- **PyTorch** — training framework (pulled in by Ultralytics)
- **OpenCV** — webcam capture and visualization
- **Python 3.10+**
- Trained on Google Colab (free T4 GPU)

## Quick start

```bash
git clone https://github.com/vrindabhandari/asl-recognition-yolo.git
cd asl-recognition-yolo
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python webcam.py
```

A window opens with your webcam feed and live bounding boxes + letter predictions overlaid. Press `q` to quit.

## Dataset

**Training:** Roboflow ASL alphabet dataset ([Lee 2024](https://universe.roboflow.com/duyguj/american-sign-language-letters-vouo0)) — varied angles, lighting, and backgrounds.

**Test:** Author-captured webcam images (in `my_data/`), held out as out-of-distribution evaluation to test deployment-realistic conditions. Captured with `capture.py`:

```bash
python capture.py
```

## Training

Fine-tuned YOLO26 from COCO-pretrained weights on Google Colab (T4 GPU) at 640×640 input resolution. We compared three configurations to study the effect of model capacity vs. training duration:

- YOLO26-medium (~21M params) for 20 epochs
- YOLO26-medium for 60 epochs
- YOLO26-nano (~3M params) for 60 epochs

Standard Ultralytics augmentation pipeline (Mosaic, HSV jitter, horizontal flip, scale/translate) and default loss weights (λ_box = 7.5, λ_cls = 0.5). Predictions filtered at a 25% confidence threshold.

## Results

| Configuration | Accuracy | Mean confidence | Sign-miss rate | Total inference time |
|---|---|---|---|---|
| YOLO26-medium (20 epochs) | 26.95% | 68.29% | 56.89% | 227 s |
| **YOLO26-medium (60 epochs)** | **41.62%** | **73.01%** | **31.78%** | 302 s |
| YOLO26-nano (60 epochs) | 23.05% | 53.28% | 68.86% | **23 s** |

Key observations:
- More training substantially raises accuracy (medium: 26.95% → 41.62% from 20 → 60 epochs)
- The nano model is ~10–13× faster at inference but pays a significant accuracy cost — the classic speed/accuracy trade-off in single-stage detection
- Mean prediction confidence correlates closely with accuracy across configurations, suggesting confidence is a useful runtime signal
- Letters **I, N, and S** remained difficult across all three configurations, suggesting they're visually ambiguous to the detector regardless of capacity or training duration

Full evaluation, methodology, and per-class confusion analysis in [paper.pdf](./paper.pdf).

## Authors

- **Vrinda Bhandari** — [@vrindabhandari](https://github.com/vrindabhandari) · vrindab@umd.edu
- **John Riganati** — [@jpr3](https://github.com/jpr3) · jpr3@umd.edu

CMSC426 (Computer Vision), University of Maryland · Spring 2026
