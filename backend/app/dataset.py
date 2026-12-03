"""Deterministic dataset preparation with train-only preprocessing."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class WorkerPartition:
    worker_id: str
    indices: np.ndarray
    class_counts: dict[int, int]
    class_proportions: dict[int, float]


@dataclass(frozen=True)
class DatasetBundle:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    partitions: tuple[WorkerPartition, ...]
    train_indices: np.ndarray
    test_indices: np.ndarray
    seed: int


def partition_training_data(
    y_train: np.ndarray,
    num_workers: int = 3,
    seed: int = 42,
    worker_ids: tuple[str, ...] | None = None,
) -> tuple[WorkerPartition, ...]:
    """Allocate each label separately using deterministic, controlled skew."""
    y = np.asarray(y_train, dtype=np.int64)
    if num_workers != 3:
        raise ValueError("label-skew allocation is configured for exactly three workers")
    ids = worker_ids or tuple(f"worker-{i}" for i in range(1, num_workers + 1))
    if len(ids) != num_workers or len(set(ids)) != num_workers:
        raise ValueError("worker IDs must be unique and match num_workers")
    labels = np.unique(y)
    if len(labels) != 2:
        raise ValueError("expected a binary classification target")
    rng = np.random.default_rng(seed)
    # Opposing class allocation patterns yield intentionally different label proportions.
    weights = np.array([[0.66, 0.24, 0.10], [0.10, 0.30, 0.60]])
    allocations: list[list[np.ndarray]] = [[] for _ in ids]
    for label_position, label in enumerate(labels):
        class_indices = np.flatnonzero(y == label)
        rng.shuffle(class_indices)
        counts = np.floor(weights[label_position] * len(class_indices)).astype(int)
        counts[-1] += len(class_indices) - int(counts.sum())
        if counts.min() < 10:
            raise ValueError(f"partition leaves fewer than 10 examples of class {label} on a worker")
        for worker_ix, chunk in enumerate(np.split(class_indices, np.cumsum(counts)[:-1])):
            allocations[worker_ix].append(chunk)
    partitions = []
    for worker_id, chunks in zip(ids, allocations, strict=True):
        indices = np.concatenate(chunks)
        rng.shuffle(indices)
        counts = {int(label): int(np.count_nonzero(y[indices] == label)) for label in labels}
        proportions = {label: count / len(indices) for label, count in counts.items()}
        partitions.append(WorkerPartition(worker_id, indices, counts, proportions))
    return tuple(partitions)


def prepare_dataset(seed: int = 42, test_size: float = 0.2) -> DatasetBundle:
    data = load_breast_cancer()
    # sklearn encodes malignant=0, benign=1; FedLab uses malignant as positive class 1.
    y = (data.target == 0).astype(np.int64)
    all_indices = np.arange(len(y))
    train_indices, test_indices = train_test_split(
        all_indices, test_size=test_size, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(data.data[train_indices])
    x_train = scaler.transform(data.data[train_indices]).astype(np.float32)
    x_test = scaler.transform(data.data[test_indices]).astype(np.float32)
    y_train, y_test = y[train_indices], y[test_indices]
    partitions = partition_training_data(y_train, seed=seed)
    return DatasetBundle(
        x_train, y_train, x_test, y_test, tuple(data.feature_names),
        ("benign", "malignant"), scaler.mean_.copy(), scaler.scale_.copy(),
        partitions, train_indices, test_indices, seed,
    )


def dataset_metadata(bundle: DatasetBundle) -> dict[str, Any]:
    return {
        "name": "Breast Cancer Wisconsin Diagnostic",
        "loader": "sklearn.datasets.load_breast_cancer",
        "target_mapping": {"0": "benign", "1": "malignant (positive class)"},
        "seed": bundle.seed,
        "train_count": len(bundle.y_train),
        "test_count": len(bundle.y_test),
        "feature_names": list(bundle.feature_names),
        "preprocessing": "StandardScaler fit on training split only",
        "partitions": [
            {"worker_id": part.worker_id, "sample_count": len(part.indices),
             "class_counts": part.class_counts, "class_proportions": part.class_proportions,
             "seed": bundle.seed, "strategy": "label_skew"}
            for part in bundle.partitions
        ],
    }
