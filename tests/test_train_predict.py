import json
from pathlib import Path

from ddi_ml.predict import predict
from ddi_ml.train import train


def test_train_and_predict(tmp_path: Path) -> None:
    data_path = Path("data/ddi_pairs.csv")
    model_path = tmp_path / "model.json"
    metrics_path = tmp_path / "metrics.json"

    metrics = train(data_path=data_path, model_path=model_path, metrics_path=metrics_path)

    assert model_path.exists()
    assert metrics_path.exists()
    assert 0.0 <= metrics["accuracy"] <= 1.0

    payload = json.loads(model_path.read_text(encoding="utf-8"))
    assert "weights" in payload

    preds = predict(data_path, model_path=model_path)
    assert "interaction_probability" in preds[0]
    assert len(preds) > 0
