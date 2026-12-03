import numpy as np
import pytest
import torch

from app.ml import create_model, evaluate, fedavg, train_local


def test_fedavg_sample_weighted_average_and_does_not_mutate_inputs():
    first = {"weight": torch.tensor([1.0, 2.0])}
    second = {"weight": torch.tensor([4.0, 8.0])}
    result = fedavg([("w1", first, 1), ("w2", second, 3)])
    assert torch.equal(result["weight"], torch.tensor([3.25, 6.5]))
    assert torch.equal(first["weight"], torch.tensor([1.0, 2.0]))


@pytest.mark.parametrize("updates", [[], [("w1", {"x": torch.ones(1)}, 1)],
    [("w1", {"x": torch.ones(1)}, 1), ("w1", {"x": torch.ones(1)}, 1)],
    [("w1", {"x": torch.ones(1)}, 1), ("w2", {"x": torch.ones(2)}, 1)],
    [("w1", {"x": torch.ones(1)}, 1), ("w2", {"x": torch.tensor([float("nan")])}, 1)]])
def test_fedavg_rejects_invalid_updates(updates):
    with pytest.raises(ValueError):
        fedavg(updates)


def test_fedavg_rejects_nonpositive_counts_and_dtype_mismatch():
    with pytest.raises(ValueError, match="positive"):
        fedavg([("w1", {"x": torch.ones(1)}, 0), ("w2", {"x": torch.ones(1)}, 1)])
    with pytest.raises(ValueError, match="dtype"):
        fedavg([("w1", {"x": torch.ones(1)}, 1), ("w2", {"x": torch.ones(1, dtype=torch.float64)}, 1)])


def test_local_training_and_metrics_have_expected_contract():
    x = np.array([[-1.0], [1.0], [-0.5], [0.5]], dtype=np.float32)
    y = np.array([0, 1, 0, 1], dtype=np.int64)
    model = create_model(1, 7)
    result = train_local(model.state_dict(), x, y, local_epochs=2, learning_rate=0.1,
                         batch_size=2, seed=7)
    assert result.sample_count == 4
    metrics = evaluate(result.state, x, y)
    assert set(metrics) == {"loss", "accuracy", "precision", "recall", "f1"}
    assert all(np.isfinite(value) for value in metrics.values())
    assert model(torch.tensor(x)).shape == (4,)


def test_metrics_use_positive_malignant_class_and_zero_division_policy():
    x = np.zeros((4, 1), dtype=np.float32)
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    state = create_model(1).state_dict()
    for value in state.values():
        value.zero_()
    state["network.4.bias"].fill_(-100)
    metrics = evaluate(state, x, y)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
