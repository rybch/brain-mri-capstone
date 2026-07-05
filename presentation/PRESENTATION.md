# Brain MRI Capstone — Presentation Outline

**Duration:** 5–10 minutes | **Slides:** 8

---

## Slide 1 — Title

**Brain MRI Tumor Classification with Transfer Learning**

- Advanced Deep Learning — Capstone Project
- Your name, date
- GitHub repo link

---

## Slide 2 — Problem

- Brain tumors require timely identification from MRI scans.
- Manual reading is slow and variable; ML can assist **research and triage workflows**.
- **Our task:** 4-class image classification from a single MRI slice.
- **Disclaimer:** Educational project — not for clinical diagnosis.

---

## Slide 3 — Dataset

- **Source:** Kaggle deduplicated brain tumour dataset (ramanarasimhakanduri)
- **Size:** 6,892 unique MRI images (after pHash deduplication)
- **Classes:** glioma, meningioma, pituitary, notumor
- **Why this dataset?** Merged sources + dedup reduces duplicate/leakage risk vs raw Nickparvar set

| Class | Count |
|-------|-------|
| glioma | ~1,734 |
| meningioma | ~1,625 |
| pituitary | ~1,663 |
| notumor | ~1,870 |

---

## Slide 4 — Approach

```
MRI image → ResNet-18 (ImageNet pretrained) → 4-class softmax
```

- **Transfer learning:** reuse low-level visual features from natural images
- **Two setups compared:**
  - Frozen backbone + train head
  - Full fine-tune (main model)
- **Augmentation:** flip, rotation, resize 224×224

---

## Slide 5 — Training setup

- Split: stratified **70% / 15% / 15%** (train / val / test)
- Optimizer: Adam, lr = 1e-4
- Loss: cross-entropy
- Early stopping on validation loss (patience = 3)
- Framework: **Python + PyTorch**

---

## Slide 6 — Results

- **Test accuracy (fine-tune):** 97.78%
- **Macro-F1 (fine-tune):** 0.977
- Show **confusion matrix** (`results/confusion_matrix.png`)
- Mention: glioma ↔ meningioma is the hardest pair

| Model | Test accuracy | Macro-F1 |
|-------|---------------|----------|
| Frozen backbone | 83.17% | 0.826 |
| Full fine-tune | **97.78%** | **0.977** |

---

## Slide 7 — Demo

- Screenshot from notebook: sample MRI → predicted class + confidence
- Use **preloaded test examples** (avoid live patient uploads in class)

---

## Slide 8 — Limitations & next steps

**Limitations**

- No patient-level split (possible slice leakage)
- Single dataset → domain shift across scanners
- Not validated for clinical deployment

**Next steps**

- Grad-CAM for explainability
- Patient-independent evaluation if IDs become available
- Larger multi-site datasets

**Disclaimer:** Research/education only — not a diagnostic tool.

---

## Speaker notes (30-second closing)

> "We built a 4-class brain MRI classifier using transfer learning on a deduplicated public dataset. The pipeline is reproducible via a Jupyter notebook and GitHub repo. Results show that fine-tuning outperforms a frozen backbone. This is an educational baseline — not a clinical product — but it demonstrates the full deep learning cycle from data to evaluation."
