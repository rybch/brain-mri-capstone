# Brain MRI Tumor Classification — Capstone Project

Multi-class brain MRI classification with **transfer learning** (ResNet-18) on a deduplicated public dataset.

**Disclaimer:** This project is for **education and research only**. It is **not** a medical device and must **not** be used for clinical diagnosis.

## Problem

Classify brain MRI scans into four categories:

| Class | Description |
|-------|-------------|
| `glioma` | Tumor arising from glial cells |
| `meningioma` | Tumor in the meninges |
| `pituitary` | Pituitary gland tumor |
| `notumor` | No tumor (healthy) |

## Dataset

**Source:** [ramanarasimhakanduri / brain-tumour-dataset](https://www.kaggle.com/datasets/ramanarasimhakanduri/brain-tumour-dataset)

This consolidated dataset merges the Nickparvar and BRISC 2025 sources and applies **perceptual-hash deduplication** (pHash), removing ~47% duplicate/near-duplicate images to reduce data leakage.

| Class | Images (approx.) |
|-------|------------------|
| glioma | 1,734 |
| meningioma | 1,625 |
| pituitary | 1,663 |
| notumor | 1,870 |
| **Total** | **6,892** |

**The dataset is not included in this repo.** See [data/README.md](data/README.md) for download instructions.

## Method

- **Model:** ResNet-18 pretrained on ImageNet, fine-tuned for 4 classes
- **Baselines:**
  - **A:** Frozen backbone + train classifier head (5 epochs)
  - **B:** Full fine-tune with early stopping (12 epochs, patience 3)
- **Split:** Stratified 70% train / 15% val / 15% test (seed 42)
- **Augmentation (train):** horizontal flip, ±10° rotation, resize 224×224
- **Metrics:** Accuracy, macro-F1, per-class report, confusion matrix

## Project structure

```
brain-mri-capstone/
├── notebooks/brain_mri_capstone.ipynb   # Main notebook (Colab-style)
├── run_pipeline.py                      # Headless training script
├── data/README.md                       # Dataset download guide
├── results/                             # Metrics and plots (after training)
├── checkpoints/                         # Saved model weights (after training)
└── presentation/PRESENTATION.md         # Slide outline for class
```

## Setup

```bash
git clone <your-repo-url>
cd brain-mri-capstone
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the dataset and place class folders under `data/raw/final_dataset_clean/` (see [data/README.md](data/README.md)).

## How to run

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

1. Upload the notebook to Colab.
2. Add the Kaggle dataset via **Add data**.
3. Update `DATA_DIR` in the setup cell to the mounted Kaggle path.

### Verify pipeline (smoke test, no real MRI data needed)

```bash
python run_pipeline.py --smoke-test
```

This runs on tiny synthetic images to verify the code path only.

## Results

After training on the **full Kaggle dataset**, record your test-set metrics here:

| Model | Test accuracy | Macro-F1 |
|-------|---------------|----------|
| Frozen backbone (A) | _run training_ | _run training_ |
| Full fine-tune (B) | _run training_ | _run training_ |

Artifacts:

- `results/metrics.json` — full metrics and classification report
- `results/confusion_matrix.png` — test-set confusion matrix
- `checkpoints/best_model.pt` — best fine-tuned weights

> **Note:** If `metrics.json` contains `"smoke_test": true`, those numbers are from the synthetic verification run only. Re-run on the real dataset before submission.

## Limitations

1. **No patient IDs** — slices from the same patient may appear in both train and test.
2. **Single public dataset** — performance may not transfer to other hospitals or scanners.
3. **Not for clinical use** — educational capstone only.
4. **Class confusion** — glioma vs meningioma is the most common error pair.

## References

- Kaggle dataset: [brain-tumour-dataset](https://www.kaggle.com/datasets/ramanarasimhakanduri/brain-tumour-dataset)
- Original Nickparvar dataset: [masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- BRISC 2025: [briscdataset/brisc20](https://www.kaggle.com/datasets/briscdataset/brisc20)
- PyTorch: https://pytorch.org/
- torchvision ResNet: https://pytorch.org/vision/stable/models/resnet.html

## License

Code in this repository is provided for academic use. The MRI dataset is subject to the Kaggle dataset license.
