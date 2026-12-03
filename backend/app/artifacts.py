"""Versioned safe JSON model artifact validation and loading."""

import json
import math
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator
import torch

from shared.protocol import TensorPayload, decode_state
from .ml import ARCHITECTURE_VERSION, HIDDEN_DIMS, create_model


class ModelArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format_version: int = 1
    architecture: str
    experiment_id: str
    seed: int
    input_dim: int
    hidden_dims: list[int]
    feature_names: list[str]
    target_mapping: dict[str, str]
    preprocessing: dict
    package_versions: dict[str, str]
    state: dict[str, TensorPayload]

    @model_validator(mode="after")
    def validate_architecture_metadata(self):
        if self.hidden_dims != list(HIDDEN_DIMS) or len(self.feature_names) != self.input_dim:
            raise ValueError("artifact model metadata does not match the supported MLP")
        mean = self.preprocessing.get("mean", [])
        scale = self.preprocessing.get("scale", [])
        if len(mean) != self.input_dim or len(scale) != self.input_dim:
            raise ValueError("artifact preprocessing dimensions do not match the input")
        if any(not math.isfinite(value) for value in [*mean, *scale]) or any(value <= 0 for value in scale):
            raise ValueError("artifact preprocessing values must be finite with positive scales")
        return self


def resolve_artifact_path(root: Path, relative_path: str) -> Path:
    root = root.resolve()
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("artifact path is missing or outside the artifact directory")
    return path


def load_model_artifact(path: Path) -> tuple[torch.nn.Module, ModelArtifact]:
    """Load JSON tensor data through the canonical model factory; never unpickle."""
    artifact = ModelArtifact.model_validate(json.loads(path.read_text(encoding="utf-8")))
    if artifact.format_version != 1 or artifact.architecture != ARCHITECTURE_VERSION:
        raise ValueError("unsupported model artifact format or architecture")
    model = create_model(artifact.input_dim, artifact.seed)
    model.load_state_dict(decode_state(artifact.state), strict=True)
    model.eval()
    return model, artifact
