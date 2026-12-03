import sys
from uuid import uuid4

sys.path.insert(0, "backend")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app import db, main
from app.models import Base, Experiment, Round, WorkerRun
from app.schemas import ExperimentConfig


async def _no_op(_experiment_id):
    return None


def test_experiment_api_creation_conflicts_and_exports(tmp_path, monkeypatch):
    sqlite_engine = create_engine(f"sqlite:///{tmp_path / 'api.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(sqlite_engine)
    old_bind = db.SessionLocal.kw.get("bind")
    db.SessionLocal.configure(bind=sqlite_engine)
    monkeypatch.setattr(main, "run_experiment", _no_op)
    try:
        with db.SessionLocal() as session:
            interrupted = Experiment(name="Interrupted", status="RUNNING",
                                     config_json=ExperimentConfig().model_dump(), current_round=1)
            session.add(interrupted)
            session.commit()
            interrupted_id = str(interrupted.id)
            round_row = Round(experiment_id=interrupted.id, round_number=1, status="RUNNING")
            session.add(round_row)
            session.flush()
            session.add(WorkerRun(experiment_id=interrupted.id, round_id=round_row.id,
                                  round_number=1, worker_id="worker-1", status="TRAINING"))
            session.commit()
        with TestClient(main.app) as client:
            reconciled = client.get(f"/api/experiments/{interrupted_id}").json()
            assert reconciled["status"] == "FAILED"
            assert "Backend restarted" in reconciled["failure_reason"]
            assert reconciled["rounds"][0]["status"] == "FAILED"
            assert reconciled["rounds"][0]["error_code"] == "BACKEND_RESTARTED"
            nodes = client.get(f"/api/experiments/{interrupted_id}/nodes").json()
            assert nodes[0]["status"] == "ERROR"
            with db.SessionLocal() as session:
                run = session.query(WorkerRun).one()
                assert run.finished_at is not None
                assert run.error_code == "BACKEND_RESTARTED"
            created = client.post("/api/experiments", json={"name": "API check", "config": {"rounds": 2}})
            assert created.status_code == 201
            experiment_id = created.json()["id"]
            assert created.json()["status"] == "CREATED"
            assert client.get(f"/api/experiments/{experiment_id}").status_code == 200
            assert len(client.get("/api/experiments").json()) == 2
            assert len(client.get(f"/api/experiments/{experiment_id}/nodes").json()) == 3
            assert client.post("/api/experiments", json={"name": "bad", "config": {"rounds": 51}}).status_code == 422
            assert client.post(f"/api/experiments/{uuid4()}/start").status_code == 404
            assert client.get(f"/api/experiments/{experiment_id}/export/model").status_code == 404
            started = client.post(f"/api/experiments/{experiment_id}/start")
            assert started.status_code == 202
            assert started.json()["status"] == "QUEUED"
            assert client.post(f"/api/experiments/{experiment_id}/start").status_code == 409
            second = client.post("/api/experiments", json={"name": "Second"}).json()["id"]
            assert client.post(f"/api/experiments/{second}/start").status_code == 409
    finally:
        db.SessionLocal.configure(bind=old_bind)
        sqlite_engine.dispose()
