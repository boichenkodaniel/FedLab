from datetime import datetime
import os
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from shared.config import BOUNDS

DEFAULT_WORKER_TIMEOUT = int(os.getenv("WORKER_TIMEOUT_SECONDS", BOUNDS["worker_timeout_seconds"]["default"]))


class ExperimentConfig(BaseModel):
    rounds: int = Field(default=BOUNDS["rounds"]["default"], ge=BOUNDS["rounds"]["min"], le=BOUNDS["rounds"]["max"])
    local_epochs: int = Field(default=BOUNDS["local_epochs"]["default"], ge=BOUNDS["local_epochs"]["min"], le=BOUNDS["local_epochs"]["max"])
    learning_rate: float = Field(default=BOUNDS["learning_rate"]["default"], ge=BOUNDS["learning_rate"]["min"], le=BOUNDS["learning_rate"]["max"])
    batch_size: int = Field(default=BOUNDS["batch_size"]["default"], ge=BOUNDS["batch_size"]["min"], le=BOUNDS["batch_size"]["max"])
    seed: int = Field(default=BOUNDS["seed"]["default"], ge=BOUNDS["seed"]["min"], le=BOUNDS["seed"]["max"])
    worker_timeout_seconds: int = Field(default=DEFAULT_WORKER_TIMEOUT, ge=BOUNDS["worker_timeout_seconds"]["min"], le=BOUNDS["worker_timeout_seconds"]["max"])


class ExperimentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    config: ExperimentConfig = Field(default_factory=ExperimentConfig)


class ExperimentItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str
    status: Literal["CREATED", "QUEUED", "RUNNING", "COMPLETED", "FAILED"]
    config_json: dict
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    current_round: int
    failure_reason: str | None


class RoundItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    round_number: int
    status: str
    started_at: datetime
    finished_at: datetime | None
    responding_worker_ids: list[str]
    accepted_worker_ids: list[str]
    metrics_json: dict | None
    error_code: str | None
    error_message: str | None


class ExperimentDetailResponse(ExperimentItem):
    rounds: list[RoundItem]


class WorkerItem(BaseModel):
    worker_id: str
    status: str
    sample_count: int
    class_counts: dict[str, int]
    class_proportions: dict[str, float]


class MetricsPoint(BaseModel):
    round_number: int
    metrics: dict[str, float]


class MetricsResponse(BaseModel):
    rounds: list[MetricsPoint]
    baseline_metrics: dict[str, float] | None
    final_metrics: dict[str, float] | None


class ErrorResponse(BaseModel):
    detail: str
