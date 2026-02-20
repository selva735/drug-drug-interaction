# Drug-Drug Interaction Prediction (Machine Learning)

This repository now contains a complete starter ML project for **drug-drug interaction (DDI) prediction** using a pure-Python logistic regression baseline (no third-party libraries required).

## Project structure

- `data/ddi_pairs.csv` – sample labeled DDI dataset.
- `src/ddi_ml/features.py` – CSV loading and feature vectorization.
- `src/ddi_ml/model.py` – logistic regression implementation.
- `src/ddi_ml/train.py` – training pipeline and evaluation.
- `src/ddi_ml/predict.py` – inference CLI for new drug pairs.
- `tests/test_train_predict.py` – end-to-end smoke test.

## Quick start

```bash
python -m ddi_ml.train
python -m ddi_ml.predict --input data/ddi_pairs.csv --output models/predictions.csv
```

## Outputs

Training writes:
- `models/ddi_model.json` (JSON model payload)
- `models/metrics.json`

Prediction writes:
- `models/predictions.csv` (if `--output` is provided)

## Notes

- The included dataset is a compact demonstration set to make the project runnable immediately.
- For production, replace with curated pharmaco-vigilance sources and richer molecular/clinical features.
