"""Run inference with a trained DDI model."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

from ddi_ml.config import MODEL_PATH
from ddi_ml.features import load_feature_rows
from ddi_ml.model import LogisticRegressionModel


def _load_model(model_path: Path) -> LogisticRegressionModel:
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    return LogisticRegressionModel(weights=payload["weights"], bias=payload["bias"])


def predict(input_csv: Path, model_path: Path = MODEL_PATH) -> List[Dict[str, str]]:
    rows = load_feature_rows(input_csv)
    model = _load_model(model_path)
    probs = model.predict_proba(rows)
    labels = model.predict(rows)

    output: List[Dict[str, str]] = []
    with input_csv.open("r", encoding="utf-8", newline="") as f:
        for row, p, label in zip(csv.DictReader(f), probs, labels):
            row["predicted_interaction"] = str(label)
            row["interaction_probability"] = f"{p:.6f}"
            output.append(row)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict interaction probability for drug pairs")
    parser.add_argument("--input", type=Path, required=True, help="Input CSV containing pair features")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to trained model")
    parser.add_argument("--output", type=Path, default=None, help="Optional output CSV path")
    args = parser.parse_args()

    predictions = predict(args.input, args.model)
    if args.output:
        fieldnames = list(predictions[0].keys()) if predictions else []
        with args.output.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(predictions)
    print(json.dumps(predictions, indent=2))


if __name__ == "__main__":
    main()
