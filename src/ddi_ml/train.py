"""Train DDI prediction model."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

from ddi_ml.config import DATA_PATH, METRICS_PATH, MODEL_DIR, MODEL_PATH
from ddi_ml.features import load_dataset
from ddi_ml.metrics import accuracy, classification_report, f1_score
from ddi_ml.model import LogisticRegressionModel


def split_train_test(X: List[Dict[str, float]], y: List[int], test_size: float = 0.25, seed: int = 42):
    idx = list(range(len(X)))
    random.Random(seed).shuffle(idx)
    cut = max(1, int(len(idx) * (1 - test_size)))
    train_idx, test_idx = idx[:cut], idx[cut:]

    X_train = [X[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_test = [y[i] for i in test_idx]
    return X_train, X_test, y_train, y_test


def train(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH) -> dict:
    dataset = load_dataset(data_path)
    X_train, X_test, y_train, y_test = split_train_test(dataset.rows, dataset.y)

    model = LogisticRegressionModel(learning_rate=0.2, epochs=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred),
        "test_samples": len(y_test),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"weights": model.weights, "bias": model.bias}
    model_path.write_text(json.dumps(payload), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DDI prediction model")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to training CSV")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to output model")
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH, help="Path to output metrics JSON")
    args = parser.parse_args()

    metrics = train(args.data, args.model, args.metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
