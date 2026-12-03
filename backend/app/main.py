import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from .dataset import dataset_metadata, prepare_dataset
from .artifacts import resolve_artifact_path
from .lifecycle import reconcile_interrupted
from .db import get_db
from .models import BaselineResult, Experiment, Round, WorkerRun
from .runtime import ARTIFACT_DIR, run_experiment
from .schemas import (ExperimentCreate, ExperimentDetailResponse, ExperimentItem,
                      MetricsResponse, RoundItem, WorkerItem)

tasks: set[asyncio.Task] = set()
start_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # In-progress jobs are not resumed after a process restart.
    from .db import SessionLocal
    with SessionLocal() as db:
        reconcile_interrupted(db)
    yield


app = FastAPI(title="FedLab API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                   allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "backend"}


@app.get("/api/experiments", response_model=list[ExperimentItem])
def list_experiments(db: Session = Depends(get_db)):
    return db.scalars(select(Experiment).order_by(Experiment.created_at.desc())).all()


@app.post("/api/experiments", response_model=ExperimentItem, status_code=201)
def create_experiment(body: ExperimentCreate, db: Session = Depends(get_db)):
    experiment = Experiment(name=body.name.strip(), status="CREATED", config_json=body.config.model_dump(), current_round=0)
    if not experiment.name:
        raise HTTPException(status_code=422, detail="Experiment name cannot be blank")
    db.add(experiment)
    db.commit()
    db.refresh(experiment)
    return experiment


@app.get("/api/experiments/{experiment_id}", response_model=ExperimentDetailResponse)
def get_experiment(experiment_id: UUID, db: Session = Depends(get_db)):
    experiment = db.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return {**ExperimentItem.model_validate(experiment).model_dump(mode="json"),
            "rounds": [RoundItem.model_validate(r).model_dump(mode="json") for r in
                       db.scalars(select(Round).where(Round.experiment_id == experiment_id).order_by(Round.round_number)).all()]}


@app.post("/api/experiments/{experiment_id}/start", response_model=ExperimentItem, status_code=202)
async def start_experiment(experiment_id: UUID, db: Session = Depends(get_db)):
    async with start_lock:
        experiment = db.get(Experiment, experiment_id)
        if experiment is None:
            raise HTTPException(status_code=404, detail="Experiment not found")
        if experiment.status != "CREATED":
            raise HTTPException(status_code=409, detail="Only a newly created experiment can be started")
        active = db.scalar(select(Experiment.id).where(Experiment.status.in_(["QUEUED", "RUNNING"])).limit(1))
        if active:
            raise HTTPException(status_code=409, detail="Another experiment is already active")
        experiment.status = "QUEUED"
        db.commit()
        db.refresh(experiment)
        task = asyncio.create_task(run_experiment(experiment_id))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return experiment


@app.get("/api/experiments/{experiment_id}/rounds", response_model=list[RoundItem])
def get_rounds(experiment_id: UUID, db: Session = Depends(get_db)):
    if db.get(Experiment, experiment_id) is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return db.scalars(select(Round).where(Round.experiment_id == experiment_id).order_by(Round.round_number)).all()


@app.get("/api/experiments/{experiment_id}/metrics", response_model=MetricsResponse)
def get_metrics(experiment_id: UUID, db: Session = Depends(get_db)):
    experiment = db.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    rounds = db.scalars(select(Round).where(Round.experiment_id == experiment_id).order_by(Round.round_number)).all()
    baseline = db.scalar(select(BaselineResult).where(BaselineResult.experiment_id == experiment_id))
    return {"rounds": [{"round_number": r.round_number, "metrics": r.metrics_json} for r in rounds if r.metrics_json],
            "baseline_metrics": baseline.metrics_json if baseline else None,
            "final_metrics": rounds[-1].metrics_json if rounds and rounds[-1].metrics_json else None}


@app.get("/api/experiments/{experiment_id}/nodes", response_model=list[WorkerItem])
def get_nodes(experiment_id: UUID, db: Session = Depends(get_db)):
    experiment = db.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    bundle = prepare_dataset(experiment.config_json["seed"])
    latest = db.scalars(select(WorkerRun).where(WorkerRun.experiment_id == experiment_id)
                        .order_by(WorkerRun.round_number.desc(), WorkerRun.id.desc())).all()
    statuses = {}
    for run in latest:
        statuses.setdefault(run.worker_id, run.status)
    metadata = dataset_metadata(bundle)
    return [{"worker_id": part["worker_id"], "status": statuses.get(part["worker_id"], "IDLE"),
             "sample_count": part["sample_count"],
             "class_counts": {str(k): v for k, v in part["class_counts"].items()},
             "class_proportions": {str(k): v for k, v in part["class_proportions"].items()}}
            for part in metadata["partitions"]]


def _artifact_path(db: Session, experiment_id: UUID, kind: str) -> Path:
    experiment = db.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    relative = experiment.final_model_path if kind == "model" else experiment.report_path
    if not relative:
        raise HTTPException(status_code=404, detail="Artifact is not available yet")
    try:
        path = resolve_artifact_path(ARTIFACT_DIR, relative)
    except ValueError:
        raise HTTPException(status_code=404, detail="Artifact is not available")
    return path


@app.get("/api/experiments/{experiment_id}/export/model")
def export_model(experiment_id: UUID, db: Session = Depends(get_db)):
    path = _artifact_path(db, experiment_id, "model")
    return FileResponse(path, media_type="application/json", filename=f"fedlab-{experiment_id}-model.json")


@app.get("/api/experiments/{experiment_id}/export/report")
def export_report(experiment_id: UUID, db: Session = Depends(get_db)):
    path = _artifact_path(db, experiment_id, "report")
    return FileResponse(path, media_type="application/json", filename=f"fedlab-{experiment_id}-report.json")
