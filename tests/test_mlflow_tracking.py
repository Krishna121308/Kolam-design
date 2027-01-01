"""MLflow tracking, on a tiny temporary dataset and a temporary tracking store."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("torch")

from kolam.dataset import DatasetConfig, generate_dataset

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tracking():
    spec = importlib.util.spec_from_file_location("mlflow_train", ROOT / "scripts" / "mlflow_train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_training_run_is_recorded_and_models_are_untouched(tracking, version, tmp_path, monkeypatch):
    data = tmp_path / "data"
    generate_dataset(DatasetConfig(output_dir=str(data), count=12, seed=1))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'ml.db').as_posix()}")
    monkeypatch.setenv("MLFLOW_ARTIFACTS", (tmp_path / "artifacts").as_uri())
    before = {p: p.read_bytes() for p in tracking.EXISTING.values()}
    tracking.setup_mlflow()
    run_id = tracking.run(version, data, out_dir=tmp_path / "models",
                          params={"epochs": 1, "batch_size": 32, "lr": 1e-3, "seed": 0})
    run = tracking.mlflow.get_run(run_id)
    assert run.data.params["epochs"] == "1" and run.data.params["model"] == f"cnn_{version}"
    for key in ("train_loss", "val_accuracy", "val_loss", "val_precision_macro",
                "val_recall_macro", "val_f1_macro"):
        assert key in run.data.metrics
    files = {a.path for a in tracking.mlflow.MlflowClient().list_artifacts(run_id)}
    assert {"model", "confusion_matrix.png"} <= files
    assert all(p.read_bytes() == b for p, b in before.items())
