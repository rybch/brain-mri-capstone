# Dataset Download

The brain MRI images used in this project are **not committed** to the repository. Download them from Kaggle and place them locally before training.

## Source

**Kaggle:** [ramanarasimhakanduri / brain-tumour-dataset](https://www.kaggle.com/datasets/ramanarasimhakanduri/brain-tumour-dataset)

This dataset merges the Nickparvar and BRISC 2025 sources and applies perceptual-hash deduplication (pHash), yielding **6,892 unique** MRI images across four classes.

## Expected folder layout

After download and extraction, class folders must be placed here:

```
data/raw/final_dataset_clean/
├── glioma/
├── meningioma/
├── pituitary/
└── notumor/
```

Each folder contains `.jpg` / `.png` image files (nested subfolders are fine).

## Download options

### Option A — Kaggle website

1. Open the [dataset page](https://www.kaggle.com/datasets/ramanarasimhakanduri/brain-tumour-dataset).
2. Click **Download** and accept the license terms.
3. Extract the archive.
4. Move or copy the four class folders into `data/raw/final_dataset_clean/`.

### Option B — Kaggle CLI

1. Install the CLI: `pip install kaggle`
2. Place your API token at `~/.kaggle/kaggle.json` (see [Kaggle API docs](https://github.com/Kaggle/kaggle-api)).
3. From the project root:

```bash
mkdir -p data/raw
kaggle datasets download -d ramanarasimhakanduri/brain-tumour-dataset -p data/raw
unzip data/raw/brain-tumour-dataset.zip -d data/raw
# Move class folders into data/raw/final_dataset_clean/ if needed
```

Adjust paths depending on how the zip is structured after extraction.

## Verify setup

From the project root, confirm image counts:

```bash
for c in glioma meningioma pituitary notumor; do
  echo -n "$c: "
  find data/raw/final_dataset_clean/$c -type f | wc -l
done
```

Expected totals:

| Class      | Images |
| ---------- | ------ |
| glioma     | 1,734  |
| meningioma | 1,625  |
| pituitary  | 1,663  |
| notumor    | 1,870  |
| **Total**  | **6,892** |

Then run training:

```bash
python run_pipeline.py
```

## Do not commit

`data/raw/` is listed in `.gitignore`. Never commit MRI images or downloaded archives to the repository.
