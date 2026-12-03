"""Bounded JSON model tensor protocol shared by coordinator and workers."""

from typing import Literal
import math

from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch

PROTOCOL_VERSION = "1.0"
from .model_constants import ARCHITECTURE_VERSION
MAX_TENSOR_VALUES = 100_000
MAX_TENSORS = 32


class TensorPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shape: list[int] = Field(max_length=8)
    dtype: Literal["float32", "float64", "int64", "int32"]
    values: list[float] = Field(max_length=MAX_TENSOR_VALUES)

    @model_validator(mode="after")
    def check_shape_and_numbers(self):
        size = math.prod(self.shape)
        if any(dimension <= 0 for dimension in self.shape):
            raise ValueError("tensor dimensions must be positive")
        if size != len(self.values) or size > MAX_TENSOR_VALUES:
            raise ValueError("tensor shape does not match bounded payload length")
        if any(not math.isfinite(value) for value in self.values):
            raise ValueError("tensor values must be finite")
        return self


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    protocol_version: str = PROTOCOL_VERSION
    experiment_id: str
    round_number: int = Field(ge=1)
    job_id: str
    architecture_version: str = ARCHITECTURE_VERSION
    model_state: dict[str, TensorPayload] = Field(min_length=1, max_length=MAX_TENSORS)
    local_epochs: int = Field(ge=1, le=20)
    learning_rate: float = Field(gt=0, le=1)
    batch_size: int = Field(ge=1, le=512)
    seed: int


class TrainResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    protocol_version: str = PROTOCOL_VERSION
    experiment_id: str
    round_number: int
    job_id: str
    worker_id: str
    status: Literal["RESPONDED", "ERROR"]
    sample_count: int = Field(ge=0)
    model_state: dict[str, TensorPayload] = Field(default_factory=dict)
    diagnostics: dict[str, float] = Field(default_factory=dict)
    duration_seconds: float = 0.0
    error_code: str | None = None
    error_message: str | None = None


def encode_state(state: dict[str, torch.Tensor]) -> dict[str, TensorPayload]:
    return {key: TensorPayload(shape=list(t.shape), dtype=str(t.dtype).removeprefix("torch."),
                               values=t.detach().cpu().reshape(-1).tolist()) for key, t in state.items()}


def decode_state(state: dict[str, TensorPayload]) -> dict[str, torch.Tensor]:
    dtypes = {"float32": torch.float32, "float64": torch.float64,
              "int64": torch.int64, "int32": torch.int32}
    return {key: torch.tensor(value.values, dtype=dtypes[value.dtype]).reshape(value.shape)
            for key, value in state.items()}
