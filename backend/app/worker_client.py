"""Bounded concurrent worker calls with quorum and strict response identity checks."""

import asyncio
import logging
import math
import uuid
from dataclasses import dataclass

import httpx
import torch

from shared.protocol import PROTOCOL_VERSION, TrainRequest, TrainResponse, decode_state, encode_state

logger = logging.getLogger("fedlab.workers")


@dataclass
class AcceptedUpdate:
    worker_id: str
    state: dict[str, torch.Tensor]
    sample_count: int
    diagnostics: dict[str, float]
    duration_seconds: float


@dataclass
class RoundOutcome:
    updates: list[AcceptedUpdate]
    responding_worker_ids: list[str]
    errors: dict[str, str]
    jobs: dict[str, str]


def validate_response_identity(payload, worker_id, experiment_id, round_number, job_id):
    if (payload.protocol_version != PROTOCOL_VERSION or payload.worker_id != worker_id or payload.experiment_id != experiment_id
        or payload.round_number != round_number or payload.job_id != job_id):
        raise ValueError("worker response identity or status mismatch")


def validate_update(payload, worker_id, experiment_id, round_number, job_id, global_state, expected_sample_counts):
    validate_response_identity(payload, worker_id, experiment_id, round_number, job_id)
    if payload.status != "RESPONDED":
        raise ValueError("worker response identity or status mismatch")
    state = decode_state(payload.model_state)
    # FedAvg performs key, shape, dtype, and finiteness checks across accepted states.
    if payload.sample_count <= 0:
        raise ValueError("worker returned an empty training update")
    if expected_sample_counts is not None and payload.sample_count != expected_sample_counts[worker_id]:
        raise ValueError("worker sample count does not match its assigned partition")
    if not math.isfinite(payload.duration_seconds) or payload.duration_seconds < 0 or any(
        not math.isfinite(value) for value in payload.diagnostics.values()
    ):
        raise ValueError("worker diagnostics must be finite and non-negative")
    if state.keys() != global_state.keys():
        raise ValueError("worker model keys do not match the global model")
    for key, tensor in state.items():
        reference = global_state[key]
        if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
            raise ValueError("worker model tensor schema does not match the global model")
        if not torch.isfinite(tensor).all():
            raise ValueError("worker model contains a non-finite value")
    return state


async def train_workers(
    worker_urls: dict[str, str], *, experiment_id: str, round_number: int,
    global_state: dict[str, torch.Tensor], local_epochs: int, learning_rate: float,
    batch_size: int, seed: int, timeout_seconds: int,
    transport: httpx.AsyncBaseTransport | None = None,
    expected_sample_counts: dict[str, int] | None = None,
) -> RoundOutcome:
    jobs = {worker_id: str(uuid.uuid4()) for worker_id in worker_urls}
    accepted: dict[str, AcceptedUpdate] = {}
    errors: dict[str, str] = {}
    responding: set[str] = set()
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds), transport=transport) as client:
        tasks = {}
        for worker_id, url in worker_urls.items():
            request = TrainRequest(
                experiment_id=experiment_id, round_number=round_number, job_id=jobs[worker_id],
                model_state=encode_state(global_state), local_epochs=local_epochs,
                learning_rate=learning_rate, batch_size=batch_size, seed=seed + round_number,
            )
            tasks[asyncio.create_task(client.post(f"{url.rstrip('/')}/train",
                                                    json=request.model_dump(mode="json")))] = worker_id
        pending = set(tasks)
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        # Give every configured worker the full round deadline to respond.
        # This lets the normal all-worker path use all three partitions;
        # when a worker is unavailable, the same deadline still permits a
        # valid two-worker quorum and late responses are cancelled below.
        while pending:
            remaining = max(0.0, deadline - asyncio.get_running_loop().time())
            if remaining == 0:
                break
            done, pending = await asyncio.wait(pending, timeout=remaining,
                                               return_when=asyncio.FIRST_COMPLETED)
            if not done:
                break
            for task in done:
                worker_id = tasks[task]
                try:
                    response = task.result()
                    response.raise_for_status()
                    payload = TrainResponse.model_validate(response.json())
                    validate_response_identity(payload, worker_id, experiment_id, round_number, jobs[worker_id])
                    if payload.status == "ERROR":
                        errors[worker_id] = payload.error_code or "worker_reported_failure"
                        responding.add(worker_id)
                        logger.warning("worker reported training failure", extra={
                            "experiment_id": experiment_id, "round_number": round_number,
                            "worker_id": worker_id, "job_id": jobs[worker_id],
                            "error_code": errors[worker_id],
                        })
                        continue
                    state = validate_update(payload, worker_id, experiment_id, round_number, jobs[worker_id], global_state, expected_sample_counts)
                    accepted[worker_id] = AcceptedUpdate(worker_id, state, payload.sample_count,
                                                         payload.diagnostics, payload.duration_seconds)
                    responding.add(worker_id)
                except Exception as exc:
                    errors[worker_id] = type(exc).__name__
                    logger.warning("worker update rejected", extra={
                        "experiment_id": experiment_id, "round_number": round_number,
                        "worker_id": worker_id, "job_id": jobs[worker_id],
                        "error_code": type(exc).__name__,
                    })
        for task in pending:
            task.cancel()
            errors[tasks[task]] = "timeout_or_late"
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    return RoundOutcome(list(accepted.values()), sorted(responding), errors, jobs)
