import pytest
from pydantic import ValidationError

from app.schemas import ExperimentConfig
from shared.config import BOUNDS


def test_defaults_and_bounds_are_read_from_shared_configuration():
    config = ExperimentConfig()
    assert config.rounds == BOUNDS["rounds"]["default"]
    assert config.worker_timeout_seconds == BOUNDS["worker_timeout_seconds"]["default"]
    with pytest.raises(ValidationError):
        ExperimentConfig(rounds=BOUNDS["rounds"]["max"] + 1)
