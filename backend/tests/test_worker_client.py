import asyncio

import httpx
import pytest
import torch

from app.ml import create_model
from app.worker_client import train_workers
from shared.protocol import encode_state


def _response(request: httpx.Request, state, *, worker_id: str, mode: str = "ok"):
    body = __import__("json").loads(request.content)
    if mode == "slow":
        raise AssertionError("slow responses should be handled asynchronously")
    return {
        "protocol_version": "1.0", "experiment_id": body["experiment_id"],
        "round_number": body["round_number"], "job_id": body["job_id"],
        "worker_id": worker_id, "status": "RESPONDED", "sample_count": 12,
        "model_state": {k: v.model_dump(mode="json") for k, v in encode_state(state).items()},
        "diagnostics": {"loss": 0.5}, "duration_seconds": 0.1,
    }


def _handler(state, modes, slow_worker=None):
    async def handle(request: httpx.Request):
        worker_id = request.url.host
        if worker_id == slow_worker:
            await asyncio.sleep(0.2)
        mode = modes.get(worker_id, "ok")
        if mode == "http_error":
            return httpx.Response(500, json={"detail": "training error"})
        payload = _response(request, state, worker_id=worker_id)
        if mode == "stale_round":
            payload["round_number"] += 1
        if mode == "bad_protocol":
            payload["protocol_version"] = "0.9"
        if mode == "bad_count":
            payload["sample_count"] = 1
        if mode == "malformed":
            payload["model_state"] = {}
        if mode == "stale_error":
            payload.update(status="ERROR", model_state={}, sample_count=0,
                           round_number=payload["round_number"] + 1, error_code="TRAINING_FAILED")
        return httpx.Response(200, json=payload)
    return handle


async def _call(modes=None, *, timeout=1, slow_worker=None):
    state = create_model(2).state_dict()
    transport = httpx.MockTransport(_handler(state, modes or {}, slow_worker))
    urls = {f"worker-{i}": f"http://worker-{i}:8001" for i in range(1, 4)}
    return await train_workers(urls, experiment_id="experiment", round_number=2, global_state=state,
                               local_epochs=1, learning_rate=0.05, batch_size=8, seed=42,
                               timeout_seconds=timeout, transport=transport,
                               expected_sample_counts={f"worker-{i}": 12 for i in range(1, 4)})


@pytest.mark.parametrize("modes,expected", [({}, 3), ({"worker-3": "http_error"}, 2),
                                               ({"worker-2": "malformed"}, 2),
                                               ({"worker-2": "stale_round"}, 2),
                                               ({"worker-2": "bad_protocol"}, 2),
                                               ({"worker-2": "bad_count"}, 2),
                                               ({"worker-2": "http_error", "worker-3": "http_error"}, 1)])
def test_worker_quorum_and_invalid_response_handling(modes, expected):
    result = asyncio.run(_call(modes))
    assert len(result.updates) == expected


def test_two_workers_meet_quorum_before_slow_third_worker_timeout():
    result = asyncio.run(_call(timeout=0.05, slow_worker="worker-3"))
    assert len(result.updates) == 2
    assert result.errors["worker-3"] == "timeout_or_late"


def test_stale_error_response_is_rejected_before_recording_worker_failure():
    result = asyncio.run(_call({"worker-3": "stale_error"}))
    assert len(result.updates) == 2
    assert "worker-3" not in result.responding_worker_ids
    assert result.errors["worker-3"] == "ValueError"
