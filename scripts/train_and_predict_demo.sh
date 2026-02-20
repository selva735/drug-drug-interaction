#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python -m ddi_ml.train
PYTHONPATH=src python -m ddi_ml.predict --input data/ddi_pairs.csv --output models/predictions.csv >/tmp/ddi_predictions.json

echo "Model and predictions generated in models/."
