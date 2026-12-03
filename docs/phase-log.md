# Implementation phase log

## Phase 0 — Repository reconnaissance

- **Result:** Complete. The starting repository contained only the supplied implementation guide and software specification.
- **Deliverable:** `docs/implementation-plan.md` records the initial gaps and implementation sequence.

## Phase 1 — Skeleton and local workflow

- **Result:** Complete. Docker Compose builds and starts PostgreSQL, the backend, frontend, and three independent worker containers. All six containers were observed healthy.
- **Verification:** `/api/health` returned `{"status":"ok","service":"backend"}`; the frontend returned HTTP 200.
- **Fix during acceptance:** Set Alembic's script location relative to `alembic.ini` so the migration can be found in the backend image.

## Phase 2 — Dataset and reproducibility

- **Result:** Complete. Deterministic stratified splitting, train-only scaler fitting, and label-skew partitioning are implemented.
- **Verification:** Unit tests cover deterministic partitions, row coverage, no leakage from the held-out test set, class representation, and training-only preprocessing.

## Phase 3 — MLP, local training, FedAvg, and baseline

- **Result:** Complete. The application runs real PyTorch local training, sample-weighted FedAvg, global held-out evaluation, and centralized baseline training.
- **Verification:** CLI run and unit coverage for MLP training, metrics, invalid FedAvg updates, and hand-calculated weighted aggregation pass.

## Phase 4 — Worker protocol

- **Result:** Complete. Three separate worker containers accept bounded, validated HTTP training requests and train only on their assigned read-only partition volumes.
- **Verification:** Compose acceptance completed one real round with updates accepted from worker-1, worker-2, and worker-3. Protocol validation is covered by endpoint tests.

## Phase 5 — Coordinator and quorum

- **Result:** Complete. The coordinator validates worker identity and updates, applies a two-worker quorum, rejects stale/invalid replies, and records worker outcomes.
- **Verification:** Live controlled failure with two available workers completed successfully using quorum 2/3. With only one available worker, the round and experiment failed with `QUORUM_NOT_REACHED`.
- **Fix during acceptance:** Allow all configured worker requests to respond up to the round deadline, so a fast 2/3 quorum does not prematurely cancel the third worker during a normal run.

## Phase 6 — Persistence and migrations

- **Result:** Complete. SQLAlchemy models and Alembic migrations run against the PostgreSQL 18 Compose service.
- **Verification:** Migration `0001_initial` applied and reported as head. Completed experiment history remained queryable after backend restart. A RUNNING experiment was marked FAILED with an interruption reason after restart.

## Phase 7 — Artifacts and reports

- **Result:** Complete. The application writes a versioned JSON model checkpoint and validated experiment report to the persistent artifact volume.
- **Verification:** Both export endpoints returned HTTP 200 with non-empty JSON artifacts after a completed Compose experiment.

## Phase 8 — REST API

- **Result:** Complete. Typed REST endpoints support experiment creation, asynchronous starts, status, rounds, metrics, worker partitions, and artifact exports.
- **Verification:** Live Compose experiment creation, asynchronous start, persisted status, metrics, node status, and exports all worked.

## Phases 9–11 — Frontend and monitoring

- **Result:** Complete. React/TypeScript frontend builds and is served by Compose; typed API helpers, experiment forms, dashboard and status polling are implemented.
- **Verification:** `npm run build` passed and the Compose frontend returned HTTP 200. API-driven experiment acceptance produced real persisted values for the dashboard.
- **Known limitation:** No dedicated frontend automated test suite is included.

## Phase 12 — Compose deployment

- **Result:** Complete. CPU-only PyTorch images build, the database migration runs at backend startup, and Compose health checks pass.
- **Fix during acceptance:** Pin the container build to `torch==2.7.0+cpu` and increase pip's download timeout; the CUDA wheel previously timed out at 865 MB.

## Phase 13 — Tests and fault paths

- **Result:** Complete for the implemented release scope.
- **Verification:** `python -m pytest backend/tests -q -p no:cacheprovider --basetemp=.tmp-pytest` passed (30 tests); `npm run build` passed. Live 3/3-worker, 2-worker-quorum, 1-worker-failure, artifact-export, and backend-restart scenarios passed.

## Phase 14 — Documentation and review

- **Result:** Complete. Setup, architecture, API, limitations, and observed verification results are documented.
- **Known product limitations:** Local single-host educational deployment; no authentication or formal privacy guarantee; one active experiment at a time; no automated browser-level frontend suite.
