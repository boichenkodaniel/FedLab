import os
import logging
from threading import Lock
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from .middleware import TrainingBodyLimit

from worker_ml import ARCHITECTURE_VERSION, train_local
from shared.protocol import (PROTOCOL_VERSION, TrainRequest, TrainResponse,
                              decode_state, encode_state)

app = FastAPI(title="FedLab Worker")
logger = logging.getLogger("fedlab.worker")
WORKER_ID = os.getenv("WORKER_ID", "worker-1")
PARTITION_PATH = Path(os.getenv("PARTITION_DIR", "/worker-data")) / "partition.npz"
completed_jobs: set[str] = set()
training_lock = Lock()


app.add_middleware(TrainingBodyLimit)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "worker_id": WORKER_ID}


@app.get("/partition")
def partition_summary() -> dict:
    if not PARTITION_PATH.is_file():
        raise HTTPException(status_code=503, detail="worker partition is not prepared")
    with np.load(PARTITION_PATH, allow_pickle=False) as partition:
        labels, counts = np.unique(partition["y"], return_counts=True)
        total = int(counts.sum())
        return {"worker_id": WORKER_ID, "sample_count": total,
                "class_counts": {str(int(k)): int(v) for k, v in zip(labels, counts)},
                "class_proportions": {str(int(k)): float(v / total) for k, v in zip(labels, counts)}}


def validate_training_request(request: TrainRequest) -> None:
    if request.protocol_version != PROTOCOL_VERSION:
        raise HTTPException(status_code=422, detail="unsupported protocol version")
    if request.architecture_version != ARCHITECTURE_VERSION:
        raise HTTPException(status_code=422, detail="unsupported model architecture")
    if request.job_id in completed_jobs:
        raise HTTPException(status_code=409, detail="job ID has already been processed")
    if not PARTITION_PATH.is_file():
        raise HTTPException(status_code=503, detail="worker partition is not prepared")


def execute_training(request: TrainRequest) -> TrainResponse:
    validate_training_request(request)
    try:
        with np.load(PARTITION_PATH, allow_pickle=False) as partition:
            x, y = partition["x"], partition["y"]
        result = train_local(decode_state(request.model_state), x, y,
                             local_epochs=request.local_epochs, learning_rate=request.learning_rate,
                             batch_size=request.batch_size, seed=request.seed)
        completed_jobs.add(request.job_id)
        return TrainResponse(
            experiment_id=request.experiment_id, round_number=request.round_number,
            job_id=request.job_id, worker_id=WORKER_ID, status="RESPONDED",
            sample_count=result.sample_count, model_state=encode_state(result.state),
            diagnostics={"loss": result.loss}, duration_seconds=result.duration_seconds,
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("local training failed", extra={
            "experiment_id": request.experiment_id, "round_number": request.round_number,
            "worker_id": WORKER_ID, "job_id": request.job_id,
        })
        return TrainResponse(
            experiment_id=request.experiment_id, round_number=request.round_number,
            job_id=request.job_id, worker_id=WORKER_ID, status="ERROR", sample_count=0,
            error_code="TRAINING_FAILED", error_message="Worker could not complete local training.",
        )


@app.post("/train", response_model=TrainResponse)
def train(request: TrainRequest) -> TrainResponse:
    """Serialize local SGD and duplicate-job checks within this worker process."""
    if not training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="worker is already training")
    try:
        return execute_training(request)
    finally:
        training_lock.release()
