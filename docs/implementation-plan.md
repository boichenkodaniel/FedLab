# FedLab repository assessment and implementation plan

## Phase 0 assessment

The repository initially contained only `FedLab_Implementation_Guide.md` and `FedLab_Software_Specification.md`. No application source, tests, frontend, backend, Docker configuration, or project package manifest existed. The fixed stack in the specification is compatible with the available runtimes: Docker 29.1.3, Docker Compose 2.40.3, Python 3.13.7, Node.js 22.20.0, and npm 10.9.3. `psql` and the Python `py` launcher are not on PATH. Docker CLI inspection was blocked because the sandbox could not read the user's Docker CLI config; no Compose project exists in the repository yet. The reported PostgreSQL 18.6.5 instance will be verified from the eventual service health check.

| Requirement | Existing implementation | Gap | Planned action |
| --- | --- | --- | --- |
| Three isolated HTTP worker containers and real PyTorch local training | None | Entire ML and worker stack missing | Add canonical dataset/model/training modules, safe protocol, and three configured worker services. |
| Reproducible train/test split, train-only preprocessing, label-skew partitions | None | Dataset pipeline missing | Implement one reusable preparation module and deterministic diagnostics/tests. |
| FedAvg, metrics, centralized baseline, quorum and round state machine | None | Algorithm/coordinator missing | Implement pure tested services, then asynchronous coordinator with accepted-update quorum. |
| FastAPI, Pydantic, SQLAlchemy 2, PostgreSQL, Alembic | None | API and persistence missing | Add typed API, migrations, restart reconciliation, and durable state transitions. |
| Model and report exports | None | Artifacts and report missing | Add versioned safe tensor checkpoint, validated JSON report, and confined download routes. |
| React + TypeScript + Vite dashboard and experiment workflow | None | Frontend missing | Add typed API client, form, list, detail monitoring, and honest empty/error states. |
| Docker Compose, health checks, persistent DB/artifact volumes | None | Local workflow missing | Add documented env defaults and buildable backend, worker, and frontend images. |
| Tests and reproducible documentation | None | No tests/docs except source specifications | Add checks alongside each phase; document commands, data assumptions, limitations, and observed results. |

## Planned phases

1. Phase 1: create the repository skeleton and minimal healthy Compose stack.
2. Phase 2: deterministic dataset preparation and label-skew partitioning.
3. Phase 3: canonical MLP, local training, metrics, FedAvg, and baseline harness.
4. Phase 4: validated safe worker protocol and three worker processes.
5. Phase 5: asynchronous coordinator, timeout, quorum, and stale/duplicate rejection.
6. Phase 6: SQLAlchemy models, Alembic migration, persistence, restart handling.
7. Phase 7: safe model artifacts and validated report generation.
8. Phase 8: documented REST API and asynchronous experiment lifecycle.
9. Phases 9–11: typed frontend, experiment dashboard/form, and live monitoring.
10. Phases 12–14: final Compose acceptance, fault checks, documentation, release review.

Each phase will be checked before moving on. Any check that cannot run because Docker or dependency access is unavailable will be recorded with the exact blocker.
