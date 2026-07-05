# Brain MRI Tumor Classification — Capstone Project

Multi-class brain MRI classification with **transfer learning** (ResNet-18) on a deduplicated public dataset.

**Disclaimer:** This project is for **education and research only**. It is **not** a medical device and must **not** be used for clinical diagnosis.

## Problem

Classify brain MRI scans into four categories:

| Class        | Description                    |
| ------------ | ------------------------------ |
| `glioma`     | Tumor arising from glial cells |
| `meningioma` | Tumor in the meninges          |
| `pituitary`  | Pituitary gland tumor          |
| `notumor`    | No tumor (healthy)             |

The goal is to build a reproducible deep-learning pipeline that classifies a single axial MRI slice into one of these classes, compare a frozen-backbone baseline against full fine-tuning, and report test-set performance with per-class metrics.

## Dataset

**Source:** [ramanarasimhakanduri / brain-tumour-dataset](https://www.kaggle.com/datasets/ramanarasimhakanduri/brain-tumour-dataset)

This consolidated dataset merges the Nickparvar and BRISC 2025 sources and applies **perceptual-hash deduplication** (pHash), removing ~47% duplicate/near-duplicate images (~13,200 → **6,892 unique** scans) to reduce data leakage.

| Class      | Images |
| ---------- | ------ |
| glioma     | 1,734  |
| meningioma | 1,625  |
| pituitary  | 1,663  |
| notumor    | 1,870  |
| **Total**  | **6,892** |

The class distribution is relatively balanced (~24–27% per class), so no class reweighting was applied.

## Exploratory data analysis

EDA (notebook Section 2) focused on understanding class balance and visual appearance before training.

**Class distribution.** Per-class counts were computed by scanning `data/raw/final_dataset_clean/` for image files. A bar chart of images per class confirms the table above — no severe imbalance that would require oversampling or weighted loss.

**Sample images.** One representative MRI slice per class was displayed for visual inspection. Tumor classes (glioma, meningioma, pituitary) show distinct mass patterns; `notumor` slices show healthy brain tissue without a focal lesion.

**Key observations.**

- Classes are visually separable at the slice level, supporting a standard CNN classifier.
- Glioma and meningioma can appear similar on certain slices — this motivated closer inspection of the confusion matrix after training.
- Full EDA plots (bar chart, sample grid) are generated in [notebooks/brain_mri_capstone.ipynb](notebooks/brain_mri_capstone.ipynb), Section 2.

## Data splitting

Images were split **stratified by class** with a fixed random seed (`42`):

| Split | Fraction | Images |
| ----- | -------- | ------ |
| Train | 70%      | 4,824  |
| Val   | 15%      | 1,034  |
| Test  | 15%      | 1,034  |

Split file paths are written to `splits/` at training time (`train.txt`, `val.txt`, `test.txt`).

## Model and training

**Architecture.** ResNet-18 pretrained on ImageNet with the final fully connected layer replaced by a 4-class linear head.

**Two setups compared.**

| Setup | Description |
| ----- | ----------- |
| **Baseline A** | Frozen backbone; train classifier head only (5 epochs) |
| **Baseline B** | Full fine-tune of all layers (up to 12 epochs, early stopping patience 3) |

**Training details.**

- Optimizer: Adam, learning rate `1e-4`
- Loss: cross-entropy
- Early stopping on validation loss (patience = 3)
- Train augmentation: resize 224×224, random horizontal flip, random rotation ±10°, ImageNet normalization
- Eval transforms: resize 224×224 + normalization only
- Batch size: 32 (CPU training used in the reported run)

**Entry points:** [run_pipeline.py](run_pipeline.py) (headless script) and [notebooks/brain_mri_capstone.ipynb](notebooks/brain_mri_capstone.ipynb) (interactive walkthrough).

## Results

Test-set performance on 1,034 held-out images:

| Model               | Test accuracy | Macro-F1 |
| ------------------- | ------------- | -------- |
| Frozen backbone (A) | 83.17%        | 0.826    |
| Full fine-tune (B)  | **97.78%**    | **0.977** |

Fine-tuning improved accuracy by **+14.6 percentage points** over the frozen backbone. Training stopped early at epoch 10 (best validation loss at epoch 7).

**Per-class test F1 (fine-tune):**

| Class      | F1-score |
| ---------- | -------- |
| glioma     | 0.969    |
| meningioma | 0.963    |
| pituitary  | 0.988    |
| notumor    | 0.989    |

Meningioma has the lowest per-class F1; glioma ↔ meningioma is the most common misclassification pair, consistent with EDA observations.

**Confusion matrix:**

![Test-set confusion matrix](results/confusion_matrix.png)

**Artifacts:**

- [results/metrics.json](results/metrics.json) — full metrics, classification report, and training history
- [results/confusion_matrix.png](results/confusion_matrix.png) — test-set confusion matrix plot
- [presentation/PRESENTATION.md](presentation/PRESENTATION.md) — slide outline for class presentation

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

---

To reproduce or extend this project, see [CONTRIBUTION.md](CONTRIBUTION.md).
