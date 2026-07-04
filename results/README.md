# Results

Generated after running training:

```bash
python run_pipeline.py
```

## Output files

| File | Description |
|------|-------------|
| `metrics.json` | Test accuracy, macro-F1, classification report, training history |
| `confusion_matrix.png` | Test-set confusion matrix plot |

## Before submission

1. Download the full Kaggle dataset (see [data/README.md](../data/README.md)).
2. Run `python run_pipeline.py` (or the Jupyter notebook).
3. Confirm `metrics.json` does **not** contain `"smoke_test": true`.
4. Copy test accuracy and macro-F1 into [README.md](../README.md) and [presentation/PRESENTATION.md](../presentation/PRESENTATION.md).

## Pipeline verification (optional)

```bash
python run_pipeline.py --smoke-test
```

Uses tiny synthetic images to verify the code path only — not valid MRI results.
