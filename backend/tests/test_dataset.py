import numpy as np

from app.dataset import partition_training_data, prepare_dataset
from sklearn.datasets import load_breast_cancer


def test_partition_is_deterministic_and_covers_training_rows_once():
    bundle = prepare_dataset(42)
    repeat = prepare_dataset(42)
    ids = [part.indices.tolist() for part in bundle.partitions]
    assert ids == [part.indices.tolist() for part in repeat.partitions]
    joined = np.concatenate([part.indices for part in bundle.partitions])
    assert sorted(joined.tolist()) == list(range(len(bundle.y_train)))
    assert len(np.unique(joined)) == len(bundle.y_train)
    assert len(set(bundle.train_indices) & set(bundle.test_indices)) == 0
    assert [p.indices.tolist() for p in bundle.partitions] != [
        p.indices.tolist() for p in prepare_dataset(43).partitions
    ]


def test_partitions_have_class_representation_and_label_skew():
    bundle = prepare_dataset(123)
    proportions = [part.class_proportions[1] for part in bundle.partitions]
    assert max(proportions) - min(proportions) >= 0.20
    assert all(min(part.class_counts.values()) >= 10 for part in bundle.partitions)


def test_scaler_statistics_are_fit_on_training_rows_only():
    bundle = prepare_dataset(17)
    raw = load_breast_cancer().data
    np.testing.assert_allclose(bundle.scaler_mean, raw[bundle.train_indices].mean(axis=0))


def test_partition_rejects_unsupported_worker_count():
    try:
        partition_training_data(np.array([0, 1] * 20), num_workers=2)
        assert False, "expected a clear configuration error"
    except ValueError as exc:
        assert "exactly three" in str(exc)
