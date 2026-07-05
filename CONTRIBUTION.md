# Contributing & Reproducing

Instructions for cloning this repository, setting up the environment, downloading data, and running training.

## Prerequisites

- Python 3.10+
- `pip`
- Optional: CUDA-capable GPU (training runs on CPU but is slower)
- [Kaggle](https://www.kaggle.com/) account for dataset download

## Quick start

```bash
git clone <your-repo-url>
cd brain-mri-capstone
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset setup

The MRI images are **not included** in this repository. Download instructions are in [data/README.md](data/README.md).

After setup, class folders must live under:

```
data/raw/final_dataset_clean/
├── glioma/
├── meningioma/
├── pituitary/
└── notumor/
```

Expected total: **~6,892 images**.

## Running training

### Option 1 — Jupyter notebook (recommended)

```bash
jupyter notebook notebooks/brain_mri_capstone.ipynb
```

Run all cells top-to-bottom after the dataset is in place.

### Option 2 — Python script

```bash
python run_pipeline.py
```

### Option 3 — Google Colab

1. Upload [notebooks/brain_mri_capstone.ipynb](notebooks/brain_mri_capstone.ipynb) to Colab.
2. Add the Kaggle dataset via **Add data**.
3. Update `DATA_DIR` in the setup cell to the mounted Kaggle path.

### Smoke test (no real MRI data)

```bash
python run_pipeline.py --smoke-test
```

Runs on tiny synthetic images to verify the code path only. Metrics from this run are not valid for evaluation (`"smoke_test": true` in `metrics.json`).

### CLI flags

| Flag | Description |
| ---- | ----------- |
| `--data-dir PATH` | Override dataset path (default: `data/raw/final_dataset_clean`) |
| `--smoke-test` | Use synthetic data instead of real MRI images |
| `--skip-frozen-baseline` | Skip baseline A (frozen backbone) training |

## Outputs

After a full training run:

| Path | Description |
| ---- | ----------- |
| `results/metrics.json` | Test accuracy, macro-F1, classification report, training history |
| `results/confusion_matrix.png` | Test-set confusion matrix plot |
| `checkpoints/best_model.pt` | Best fine-tuned weights (~43 MB, gitignored) |
| `splits/train.txt`, `val.txt`, `test.txt` | Generated split lists (gitignored) |

## Project structure

```
brain-mri-capstone/
├── README.md                            # Capstone description (EDA, training, results)
├── CONTRIBUTION.md                      # This file
├── run_pipeline.py                      # Headless training script
├── requirements.txt
├── notebooks/brain_mri_capstone.ipynb   # Interactive notebook
├── data/README.md                       # Dataset download guide
├── splits/README.md                     # Split file format
├── results/
│   ├── metrics.json                     # Committed test metrics
│   └── confusion_matrix.png             # Committed test plot
├── presentation/PRESENTATION.md         # Slide outline
└── checkpoints/                         # Gitignored — created by training
```

## Reproducibility

- Random seed: `42` (Python, NumPy, PyTorch)
- Stratified split: 70% train / 15% val / 15% test
- Full training on CPU takes roughly **1+ hour** for ~6,892 images
- Confirm `"smoke_test": false` in `results/metrics.json` before treating metrics as final

## What's not in the repo

The following are listed in `.gitignore` and must be obtained or generated locally:

| Path | Reason |
| ---- | ------ |
| `data/raw/` | Large MRI dataset (download from Kaggle) |
| `checkpoints/` | Model weights (~43 MB) |
| `splits/*.txt` | Machine-specific absolute paths |
| `.kaggle/` | Kaggle API credentials |
