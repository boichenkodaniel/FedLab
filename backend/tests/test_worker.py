import sys
import importlib

sys.path.insert(0, "backend")
sys.modules.setdefault("worker_ml", importlib.import_module("app.ml"))

import numpy as np
import torch
from fastapi.testclient import TestClient

from app.ml import create_model
from shared.protocol import encode_state
from worker.app import main as worker


def test_worker_trains_only_from_its_assigned_partition_and_rejects_duplicate_job(tmp_path, monkeypatch):
    partition_path = tmp_path / "worker.npz"
    x = np.array([[-1.0], [1.0], [-0.5], [0.5]], dtype=np.float32)
    y = np.array([0, 1, 0, 1], dtype=np.int64)
    np.savez_compressed(partition_path, x=x, y=y)
    monkeypatch.setattr(worker, "PARTITION_PATH", partition_path)
    monkeypatch.setattr(worker, "WORKER_ID", "worker-1")
    worker.completed_jobs.clear()
    state = create_model(1).state_dict()
    body = {
        "protocol_version": "1.0", "experiment_id": "exp-1", "round_number": 1,
        "job_id": "job-1", "architecture_version": "mlp-binary-v1",
        "model_state": {k: v.model_dump(mode="json") for k, v in encode_state(state).items()},
        "local_epochs": 1, "learning_rate": 0.05, "batch_size": 8, "seed": 7,
    }
    with TestClient(worker.app) as client:
        worker.training_lock.acquire()
        try:
            assert client.post("/train", json=body).status_code == 409
        finally:
            worker.training_lock.release()
        response = client.post("/train", json=body)
        assert response.status_code == 200
        assert response.json()["sample_count"] == 4
        assert response.json()["worker_id"] == "worker-1"
        assert client.post("/train", json=body).status_code == 409
        assert client.get("/partition").json()["sample_count"] == 4
        bad = dict(body, job_id="job-2", round_number=0)
        assert client.post("/train", json=bad).status_code == 422
        assert client.post("/train", content=b"x" * 8_000_001,
                           headers={"content-type": "application/json"}).status_code == 413
