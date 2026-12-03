"""Coordinator failures must leave no apparently active child records."""

import asyncio
import sys
import json
import pytest

sys.path.insert(0, "backend")

from sqlalchemy import create_engine, select

from app import db, runtime
from app.models import Base, Experiment, Round, WorkerRun
from app.schemas import ExperimentConfig
from app.ml import train_local
from app.worker_client import AcceptedUpdate, RoundOutcome
from app.artifacts import load_model_artifact
from app.models import BaselineResult


def test_coordinator_exception_closes_round_and_workers(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'runtime.db'}",
                           connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    old_bind = db.SessionLocal.kw.get("bind")
    db.SessionLocal.configure(bind=engine)
    monkeypatch.setattr(runtime, "WORKER_DATA_DIR", tmp_path / "partitions")

    async def fail_workers(*args, **kwargs):
        raise ValueError("unexpected transport failure")

    monkeypatch.setattr(runtime, "train_workers", fail_workers)
    try:
        with db.SessionLocal() as session:
            experiment = Experiment(name="Failure regression", status="QUEUED",
                                    config_json=ExperimentConfig(rounds=1).model_dump())
            session.add(experiment)
            session.commit()
            experiment_id = experiment.id
        asyncio.run(runtime.run_experiment(experiment_id))
        with db.SessionLocal() as session:
            assert session.get(Experiment, experiment_id).status == "FAILED"
            round_row = session.scalar(select(Round))
            assert round_row.status == "FAILED"
            assert round_row.finished_at is not None
            assert round_row.error_code == "COORDINATOR_FAILED"
            runs = session.scalars(select(WorkerRun)).all()
            assert len(runs) == 3
            assert all(run.status == "ERROR" and run.finished_at is not None for run in runs)
    finally:
        db.SessionLocal.configure(bind=old_bind)
        engine.dispose()


@pytest.mark.parametrize("worker_count,expected", [(3, "COMPLETED"), (2, "COMPLETED"), (1, "FAILED")])
def test_runtime_persists_rounds_baseline_and_exports(tmp_path, monkeypatch, worker_count, expected):
    engine = create_engine(f"sqlite:///{tmp_path / 'run.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    old_bind = db.SessionLocal.kw.get("bind")
    db.SessionLocal.configure(bind=engine)
    monkeypatch.setattr(runtime, "WORKER_DATA_DIR", tmp_path / "partitions")
    monkeypatch.setattr(runtime, "ARTIFACT_DIR", tmp_path / "artifacts")

    async def local_workers(urls, **request):
        import numpy as np
        updates = []
        for worker_id in list(urls)[:worker_count]:
            with np.load(runtime.WORKER_DATA_DIR / worker_id / "partition.npz") as data:
                result = train_local(request["global_state"], data["x"], data["y"],
                                     local_epochs=1, learning_rate=0.05, batch_size=32, seed=42)
            updates.append(AcceptedUpdate(worker_id, result.state, result.sample_count,
                                          {"loss": result.loss}, result.duration_seconds))
        missing = {worker: "timeout_or_late" for worker in list(urls)[worker_count:]}
        return RoundOutcome(updates, [u.worker_id for u in updates], missing, {})

    monkeypatch.setattr(runtime, "train_workers", local_workers)
    try:
        with db.SessionLocal() as session:
            experiment = Experiment(name="Full runtime", status="QUEUED",
                                    config_json=ExperimentConfig(rounds=2, local_epochs=1).model_dump())
            session.add(experiment)
            session.commit()
            experiment_id = experiment.id
        asyncio.run(runtime.run_experiment(experiment_id))
        with db.SessionLocal() as session:
            experiment = session.get(Experiment, experiment_id)
            assert experiment.status == expected
            rounds = session.scalars(select(Round).order_by(Round.round_number)).all()
            if expected == "COMPLETED":
                assert len(rounds) == 2
                assert all(r.status == "COMPLETED" and len(r.accepted_worker_ids) == worker_count for r in rounds)
                assert session.scalar(select(BaselineResult)).metrics_json
                load_model_artifact(runtime.ARTIFACT_DIR / experiment.final_model_path)
                report = json.loads((runtime.ARTIFACT_DIR / experiment.report_path).read_text())
                assert report["final_federated_metrics"] == rounds[-1].metrics_json
                assert report["baseline_training"]["epochs"] == 2
            else:
                assert rounds[0].error_code == "QUORUM_NOT_REACHED"
                assert experiment.final_model_path is None
                assert session.scalar(select(BaselineResult)) is None
    finally:
        db.SessionLocal.configure(bind=old_bind)
        engine.dispose()
