# Anomaly Lab

Unsupervised anomaly detection on **images** (product defects) and **machine sounds** (faults),
trained **only on normal examples**.

In real factories you rarely have enough examples of every defect or failure. These models learn
what "normal" looks or sounds like, and flag anything that deviates from it, including defect types
they have never seen.

> Status: work in progress. Week 1 (image) is implemented; results below are filled in as runs finish.

## Roadmap

- [x] Week 1: image anomaly detection on one MVTec AD category (PatchCore vs. PaDiM), defect heatmaps
- [ ] Week 2: casting-product images, "trained on normal only" vs. a supervised classifier
- [ ] Week 3: machine-sound anomaly detection (DCASE Task 2, one machine type), own autoencoder vs. official baseline
- [ ] Week 4: one Gradio demo for both, results table, write-up

## Results

Backbone: resnet18 (ImageNet), laptop CPU, single runs. PatchCore uses a 1% coreset.

| Category | Model | Image AUROC | Pixel AUROC | Pixel F1 | Fit time | ms / image |
| --- | --- | --- | --- | --- | --- | --- |
| bottle | PaDiM | 0.998 | 0.978 | 0.668 | 29 s | 136 |
| bottle | PatchCore | 1.000 | 0.978 | 0.668 | 141 s | 148 |
| screw | PaDiM | 0.759 | 0.974 | 0.206 | 47 s | 430* |
| screw | PatchCore | 0.949 | 0.985 | 0.385 | 612 s | 176 |

\* Probably affected by background load; timings are single runs.

**Findings**
- On an easy category (bottle) both models are near-perfect, so the cheaper PaDiM is enough.
- On screw, where parts appear at different rotations, PatchCore beats PaDiM by 19 AUROC points.
  PaDiM models one Gaussian per pixel position; PatchCore's position-free memory bank tolerates rotation.
- PaDiM's image F1 on screw (0.862) is barely above a trivial "everything is defective" baseline (≈0.853),
  because the test set has 119 defective and 41 good images.
- Pixel AUROC stays high even when localisation is poor (pixel F1 0.21): with tiny defects,
  the many easy background pixels dominate AUROC.

### PatchCore coreset ablation (bottle)

| Coreset | Memory bank | Image AUROC | Pixel AUROC | Fit time | ms / image |
| --- | --- | --- | --- | --- | --- |
| 10% | ~21,400 patches | 1.000 | 0.978 | 1209 s | 310 |
| 1% | ~2,140 patches | 1.000 | 0.978 | 141 s | 148 |
| 0.1% | ~210 patches | 0.994 | 0.974 | 32 s | 417* |

A 1% coreset keeps full accuracy and trains 8.6x faster than 10%; at 0.1% accuracy starts to drop.

## Setup

Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install --upgrade pip
# 1) install PyTorch for your machine: https://pytorch.org/get-started/locally/
# 2) then the rest:
pip install -r requirements.txt
pytest -q
```

## Run

```bash
python -m anomaly_lab.train_image --category bottle --model patchcore --backbone resnet18
python -m anomaly_lab.train_image --category bottle --model padim
```

The chosen MVTec AD category is downloaded automatically on the first run into `datasets/`.
In VS Code, the same runs are available under **Run and Debug**.

## Project structure

```
anomaly_lab/
  heatmap.py        # anomaly map -> coloured overlay panels (no torch needed, unit-tested)
  train_image.py    # train / test / predict with anomalib, save metrics, scores and heatmaps
tests/              # fast tests that run without a GPU or the dataset
.vscode/            # interpreter, test and run configurations
```

## Data and licences

- **MVTec AD**: CC BY-NC-SA 4.0, non-commercial use only. Not redistributed here; downloaded by the code.
- Datasets, outputs and model checkpoints are excluded from git (`.gitignore`).

## Limitations

To be written as results come in (e.g. which defect types are missed, speed on CPU, sensitivity to
lighting and alignment).
