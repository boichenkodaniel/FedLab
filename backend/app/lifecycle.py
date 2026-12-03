"""Consistent terminal states for experiments and their active child records."""
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import Experiment, Round, WorkerRun


def mark_failed(db: Session, experiment: Experiment, reason: str, code: str) -> None:
    """Update one aggregate; the caller owns the transaction."""
    experiment.status = "FAILED"
    experiment.failure_reason = reason
    experiment.finished_at = datetime.now(timezone.utc)
    for model, active_status, failed_status in (
        (Round, "RUNNING", "FAILED"), (WorkerRun, "TRAINING", "ERROR")
    ):
        for row in db.scalars(select(model).where(
            model.experiment_id == experiment.id, model.status == active_status
        )):
            row.status = failed_status
            row.finished_at = experiment.finished_at
            row.error_code = code
            row.error_message = reason


def reconcile_interrupted(db: Session) -> None:
    for experiment in db.scalars(select(Experiment).where(
        Experiment.status.in_(["QUEUED", "RUNNING"])
    )):
        mark_failed(db, experiment,
                    "Backend restarted while the experiment was in progress. Start a new experiment to retry.",
                    "BACKEND_RESTARTED")
    db.commit()
