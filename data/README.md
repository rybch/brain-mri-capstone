# Dataset Setup

The MRI images are **not** included in this repository. Download them from Kaggle:

**Dataset:** [Brain Tumour Dataset (Consolidated, Cleaned & Deduplicated)](https://www.kaggle.com/datasets/ramanarasimhakanduri/brain-tumour-dataset)

## Manual download

1. Open the Kaggle dataset page and click **Download**.
2. Extract the archive.
3. Place the class folders under:

```
data/raw/final_dataset_clean/
├── glioma/
├── meningioma/
├── pituitary/
└── notumor/
```

Expected totals (approximate):

| Class      | Images |
|------------|--------|
| glioma     | 1,734  |
| meningioma | 1,625  |
| pituitary  | 1,663  |
| notumor    | 1,870  |
| **Total**  | **6,892** |

## Kaggle API (optional)

```bash
pip install kaggle
# Place kaggle.json in ~/.kaggle/ (never commit this file)
kaggle datasets download -d ramanarasimhakanduri/brain-tumour-dataset -p data/raw
unzip data/raw/brain-tumour-dataset.zip -d data/raw
# Move final_dataset_clean/ to data/raw/final_dataset_clean/
```

## Google Colab

1. Upload `notebooks/brain_mri_capstone.ipynb` to Colab.
2. Add the Kaggle dataset via **Add data** → search `ramanarasimhakanduri brain-tumour`.
3. Update `DATA_DIR` in the notebook to the mounted path.
