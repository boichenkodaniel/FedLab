"""Canonical PyTorch model, training, evaluation, and FedAvg utilities."""

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


from shared.model_constants import ARCHITECTURE_VERSION, HIDDEN_DIMS


class BinaryMLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_DIMS[0]), nn.ReLU(),
            nn.Linear(HIDDEN_DIMS[0], HIDDEN_DIMS[1]), nn.ReLU(),
            nn.Linear(HIDDEN_DIMS[1], 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def create_model(input_dim: int, seed: int = 42) -> BinaryMLP:
    torch.manual_seed(seed)
    return BinaryMLP(input_dim)


@dataclass(frozen=True)
class TrainingResult:
    state: dict[str, torch.Tensor]
    sample_count: int
    loss: float
    duration_seconds: float


def train_epoch(model, loader, optimizer, loss_fn, sample_count: int) -> float:
    weighted_loss = 0.0
    for batch_x, batch_y in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(batch_x), batch_y)
        loss.backward()
        optimizer.step()
        weighted_loss += float(loss.detach()) * len(batch_x)
    return weighted_loss / sample_count


def train_local(
    state: Mapping[str, torch.Tensor], x: np.ndarray, y: np.ndarray,
    *, local_epochs: int, learning_rate: float, batch_size: int, seed: int,
) -> TrainingResult:
    if len(x) == 0 or len(x) != len(y):
        raise ValueError("local training data must be non-empty and aligned")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = create_model(x.shape[1], seed)
    model.load_state_dict(state, strict=True)
    model.train()
    features = torch.as_tensor(x, dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.float32)
    loader = DataLoader(TensorDataset(features, labels), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    import time
    started = time.perf_counter()
    last_loss = 0.0
    for _ in range(local_epochs):
        last_loss = train_epoch(model, loader, optimizer, loss_fn, len(features))
    elapsed = time.perf_counter() - started
    return TrainingResult({key: value.detach().clone() for key, value in model.state_dict().items()},
                          len(features), last_loss, elapsed)


def evaluate(state: Mapping[str, torch.Tensor], x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    model = create_model(x.shape[1])
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(x, dtype=torch.float32))
        loss = float(nn.BCEWithLogitsLoss()(logits, torch.as_tensor(y, dtype=torch.float32)))
        predictions = (torch.sigmoid(logits) >= 0.5).to(torch.int64).numpy()
    return {
        "loss": loss,
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, predictions, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y, predictions, pos_label=1, zero_division=0)),
    }


def validate_aggregation_updates(updates) -> None:
    if len(updates) < 2:
        raise ValueError("FedAvg requires at least two accepted worker updates")
    worker_ids = [worker_id for worker_id, _, _ in updates]
    if len(set(worker_ids)) != len(worker_ids):
        raise ValueError("worker IDs must be unique")
    reference = updates[0][1]
    if not reference:
        raise ValueError("model state cannot be empty")
    for worker_id, state, count in updates:
        if count <= 0:
            raise ValueError(f"sample count must be positive for {worker_id}")
        if state.keys() != reference.keys():
            raise ValueError("model state keys differ")
        for key, tensor in state.items():
            base = reference[key]
            if tensor.shape != base.shape:
                raise ValueError(f"incompatible tensor schema for {key}")
            if tensor.dtype != base.dtype:
                raise ValueError(f"incompatible tensor dtype for {key}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"non-finite tensor value in {key}")


def fedavg(
    updates: Sequence[tuple[str, Mapping[str, torch.Tensor], int]],
) -> dict[str, torch.Tensor]:
    validate_aggregation_updates(updates)
    reference = updates[0][1]
    total = sum(count for _, _, count in updates)
    result: dict[str, torch.Tensor] = {}
    for key, tensor in reference.items():
        if tensor.is_floating_point():
            acc = torch.zeros_like(tensor)
            for _, state, count in updates:
                acc.add_(state[key], alpha=count / total)
            result[key] = acc
        else:
            result[key] = tensor.clone()
    return result


def train_centralized(
    x: np.ndarray, y: np.ndarray, *, epochs: int, learning_rate: float,
    batch_size: int, seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    model = create_model(x.shape[1], seed)
    result = train_local(model.state_dict(), x, y, local_epochs=epochs,
                         learning_rate=learning_rate, batch_size=batch_size, seed=seed)
    return result.state, {"loss": result.loss}
