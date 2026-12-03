"""Experiment stages with explicit persistence and export boundaries."""

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import numpy as np
from sqlalchemy import select

from .dataset import dataset_metadata, prepare_dataset
from .db import SessionLocal
from .ml import create_model, evaluate, fedavg, train_centralized
from .models import BaselineResult, Experiment, Round, WorkerRun
from .worker_client import train_workers
from .lifecycle import mark_failed
from .reporting import build_model_payload, build_report

logger = logging.getLogger("fedlab.coordinator")

ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "./artifacts")).resolve()
WORKER_DATA_DIR = Path(os.getenv("WORKER_DATA_DIR", "./worker-data")).resolve()
WORKER_IDS = ("worker-1", "worker-2", "worker-3")
WORKER_URLS = dict(zip(WORKER_IDS, os.getenv("WORKER_URLS", "http://worker-1:8001,http://worker-2:8001,http://worker-3:8001").split(","), strict=True))


def prepare_worker_data(seed: int) -> dict:
    bundle = prepare_dataset(seed)
    WORKER_DATA_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for partition in bundle.partitions:
        worker_directory = WORKER_DATA_DIR / partition.worker_id
        worker_directory.mkdir(parents=True, exist_ok=True)
        path = worker_directory / "partition.npz"
        with path.open("wb") as handle:
            np.savez_compressed(handle, x=bundle.x_train[partition.indices], y=bundle.y_train[partition.indices])
        summaries.append({"worker_id": partition.worker_id, "sample_count": len(partition.indices),
                          "class_counts": {str(k): v for k, v in partition.class_counts.items()},
                          "class_proportions": {str(k): v for k, v in partition.class_proportions.items()}})
    return {"bundle": bundle, "summaries": summaries}


def _save_json_artifact(experiment_id: UUID, suffix: str, payload: dict) -> str:
    directory = ARTIFACT_DIR / str(experiment_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{suffix}.json"
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return str(path.relative_to(ARTIFACT_DIR))


def start_run(experiment_id: UUID) -> Experiment | None:
    with SessionLocal() as db:
        experiment = db.get(Experiment, experiment_id)
        if experiment is None or experiment.status != "QUEUED":
            return None
        experiment.status = "RUNNING"
        experiment.started_at = datetime.now(timezone.utc)
        db.commit()

    return experiment


def start_round(experiment_id: UUID, round_number: int) -> int | None:
    with SessionLocal() as db:
        experiment = db.get(Experiment, experiment_id)
        if experiment is None or experiment.status != "RUNNING":
            return None
        experiment.current_round = round_number
        round_row = Round(experiment_id=experiment_id, round_number=round_number, status="RUNNING",
                          responding_worker_ids=[], accepted_worker_ids=[])
        db.add(round_row)
        db.flush()
        for worker_id in WORKER_IDS:
            db.add(WorkerRun(experiment_id=experiment_id, round_id=round_row.id,
                             round_number=round_number, worker_id=worker_id,
                             status="TRAINING", sample_count=0))
        db.commit()
        return round_row.id


async def request_round_updates(experiment_id, round_number, config, global_state, prepared):
    return await train_workers(
        WORKER_URLS, experiment_id=str(experiment_id), round_number=round_number,
        global_state=global_state, local_epochs=config["local_epochs"],
        learning_rate=config["learning_rate"], batch_size=config["batch_size"],
        seed=config["seed"], timeout_seconds=config["worker_timeout_seconds"],
        expected_sample_counts={item["worker_id"]: item["sample_count"] for item in prepared["summaries"]},
    )


def record_worker_outcome(experiment_id, round_number, round_id, outcome, errors) -> None:
    accepted_ids = [update.worker_id for update in outcome.updates]
    with SessionLocal() as db:
        round_row = db.get(Round, round_id)
        round_row.responding_worker_ids = outcome.responding_worker_ids
        round_row.accepted_worker_ids = accepted_ids
        for worker_id in WORKER_IDS:
            update = next((u for u in outcome.updates if u.worker_id == worker_id), None)
            err = outcome.errors.get(worker_id)
            status = "RESPONDED" if update else ("TIMEOUT" if err == "timeout_or_late" else "ERROR")
            worker_run = db.scalar(select(WorkerRun).where(
                WorkerRun.experiment_id == experiment_id,
                WorkerRun.round_number == round_number,
                WorkerRun.worker_id == worker_id,
            ))
            worker_run.status = status
            worker_run.sample_count = update.sample_count if update else 0
            worker_run.finished_at = datetime.now(timezone.utc)
            worker_run.error_code = err
            worker_run.error_message = "Worker response was unavailable or invalid" if err else None
            if err:
                errors.append({"round": round_number, "worker_id": worker_id, "error": err})
        db.commit()


def require_quorum(round_id: int, outcome) -> None:
    with SessionLocal() as db:
        round_row = db.get(Round, round_id)
        if len(outcome.updates) < 2:
            round_row.status = "FAILED"
            round_row.error_code = "QUORUM_NOT_REACHED"
            round_row.error_message = "Fewer than two valid workers responded before timeout."
            round_row.finished_at = datetime.now(timezone.utc)
            db.commit()
            raise RuntimeError(round_row.error_message)


def complete_round(round_id, round_number, outcome, metrics) -> dict:
    with SessionLocal() as db:
        round_row = db.get(Round, round_id)
        round_row.metrics_json = metrics
        round_row.status = "COMPLETED"
        round_row.finished_at = datetime.now(timezone.utc)
        db.commit()
        return {"round_number": round_number,
                "accepted_worker_ids": [u.worker_id for u in outcome.updates],
                "sample_counts": {u.worker_id: u.sample_count for u in outcome.updates},
                "metrics": metrics, "started_at": round_row.started_at.isoformat(),
                "finished_at": round_row.finished_at.isoformat()}


async def run_round(experiment_id, round_number, config, global_state, prepared, errors):
    round_id = start_round(experiment_id, round_number)
    if round_id is None:
        return None
    outcome = await request_round_updates(experiment_id, round_number, config, global_state, prepared)
    record_worker_outcome(experiment_id, round_number, round_id, outcome, errors)
    require_quorum(round_id, outcome)
    state = fedavg([(u.worker_id, u.state, u.sample_count) for u in outcome.updates])
    bundle = prepared["bundle"]
    metrics = await asyncio.to_thread(evaluate, state, bundle.x_test, bundle.y_test)
    return state, complete_round(round_id, round_number, outcome, metrics)


async def run_baseline(bundle, config) -> dict:
    baseline_state, _ = await asyncio.to_thread(
        train_centralized,
        bundle.x_train, bundle.y_train, epochs=config["rounds"] * config["local_epochs"],
        learning_rate=config["learning_rate"], batch_size=config["batch_size"], seed=config["seed"],
    )
    baseline_metrics = await asyncio.to_thread(evaluate, baseline_state, bundle.x_test, bundle.y_test)
    return baseline_metrics


def export_results(experiment, prepared, state, rounds, final_metrics, baseline_metrics, errors):
    config = experiment.config_json
    bundle = prepared["bundle"]
    experiment_id = experiment.id
    metadata = dataset_metadata(bundle)
    model_payload = build_model_payload(experiment_id, config, bundle, state, metadata)
    model_path = _save_json_artifact(experiment_id, "model", model_payload)
    report = build_report(experiment_id, experiment.name, experiment.created_at.isoformat(),
                          experiment.started_at.isoformat(), config, metadata, rounds,
                          final_metrics, baseline_metrics, errors)
    report_path = _save_json_artifact(experiment_id, "report", report)
    return model_path, report_path


def complete_experiment(experiment_id, config, baseline_metrics, model_path, report_path) -> None:
    with SessionLocal() as db:
        db.add(BaselineResult(experiment_id=experiment_id, metrics_json=baseline_metrics,
                              training_config_json={"epochs": config["rounds"] * config["local_epochs"]}))
        experiment = db.get(Experiment, experiment_id)
        experiment.final_model_path = model_path
        experiment.report_path = report_path
        experiment.status = "COMPLETED"
        experiment.finished_at = datetime.now(timezone.utc)
        db.commit()


def fail_experiment(experiment_id: UUID, exc: Exception) -> None:
    with SessionLocal() as db:
        experiment = db.get(Experiment, experiment_id)
        if experiment and experiment.status not in ("COMPLETED", "FAILED"):
            reason = (
                str(exc)[:500] if isinstance(exc, RuntimeError) and "Fewer than two valid" in str(exc)
                else "The experiment failed during worker training, evaluation, persistence, or export."
            )
            mark_failed(db, experiment, reason, "COORDINATOR_FAILED")
            db.commit()


async def run_experiment(experiment_id: UUID) -> None:
    """Coordinate stages; persistence and payload details live in dedicated helpers."""
    try:
        experiment = start_run(experiment_id)
        if experiment is None:
            return
        config = experiment.config_json
        prepared = await asyncio.to_thread(prepare_worker_data, config["seed"])
        bundle = prepared["bundle"]
        state = create_model(bundle.x_train.shape[1], config["seed"]).state_dict()
        rounds, errors = [], []
        for number in range(1, config["rounds"] + 1):
            result = await run_round(experiment_id, number, config, state, prepared, errors)
            if result is None:
                return
            state, round_report = result
            rounds.append(round_report)
        baseline = await run_baseline(bundle, config)
        model_path, report_path = export_results(
            experiment, prepared, state, rounds, rounds[-1]["metrics"], baseline, errors)
        complete_experiment(experiment_id, config, baseline, model_path, report_path)
    except Exception as exc:
        logger.exception("experiment failed", extra={"experiment_id": str(experiment_id)})
        fail_experiment(experiment_id, exc)
