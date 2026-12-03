import json

import pytest
import torch

from app.artifacts import load_model_artifact, resolve_artifact_path
from app.ml import ARCHITECTURE_VERSION, create_model
from shared.protocol import encode_state


def test_model_artifact_uses_supported_safe_loading_path(tmp_path):
    state = create_model(2, 9).state_dict()
    payload = {
        "format_version": 1, "architecture": ARCHITECTURE_VERSION,
        "experiment_id": "123", "seed": 9, "input_dim": 2, "hidden_dims": [32, 16],
        "feature_names": ["a", "b"], "target_mapping": {"0": "benign", "1": "malignant"},
        "preprocessing": {"type": "StandardScaler", "mean": [0, 0], "scale": [1, 1]},
        "package_versions": {"python": "3.12", "torch": "2.7"},
        "state": {key: value.model_dump(mode="json") for key, value in encode_state(state).items()},
    }
    artifact_path = tmp_path / "model.json"
    artifact_path.write_text(json.dumps(payload), encoding="utf-8")
    model, artifact = load_model_artifact(artifact_path)
    assert artifact.experiment_id == "123"
    assert model(torch.zeros((3, 2))).shape == (3,)


def test_artifact_path_cannot_escape_root(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        resolve_artifact_path(root, "../outside.json")
    inside = root / "report.json"
    inside.write_text("{}", encoding="utf-8")
    assert resolve_artifact_path(root, "report.json") == inside.resolve()
