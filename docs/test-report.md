# Verification report

## SRP refactoring verification — 2026-11-18

35 backend tests passed after refactoring orchestration, shared lifecycle,
worker validation, training epoch, aggregation validation and worker locking.
TypeScript/Vite build passed. Rebuilt current Compose images passed all
four acceptance scenarios in `scripts/verify_compose.py`; services were
restored and health checks passed. `scripts/verify_ui.cjs` passed form,
launch, polling to completion, export-link availability and delayed previous
detail-response regression checks in Chromium. Review details and remaining
limitations are in `code-review.md`. Earlier sections below describe the
previous implementation snapshots.

## Repeat verification — 2026-11-18

The current images were rebuilt and started after Docker Desktop became
available. Migration `0001_initial (head)` was confirmed. The executable
acceptance script `scripts/verify_compose.py` passed: two rounds accepting
all three workers, completion with two workers, `QUORUM_NOT_REACHED` with
one worker, report download and safe model loading inside the backend,
forced backend restart reconciliation of active rounds/workers, and
preservation of completed history and its report. Frontend HTTP returned
200. Workers were restored afterwards. Exact experiment IDs are stored in
`compose-acceptance.json`. The backend suite passed 31 tests before this
container verification. Browser interaction tests remain outstanding.

The sections below retain results from the earlier implementation checks.

## Local checks

| Check | Result |
| --- | --- |
| `python -m pytest backend/tests -q -p no:cacheprovider --basetemp=.tmp-pytest` | Passed: 30 tests covering dataset split/partitions and scaler isolation, MLP and metrics, FedAvg validation, safe artifacts/path confinement, tensor protocol, worker endpoints, quorum and timeout behavior, API validation/conflicts/exports, restart reconciliation, and shared bounds. |
| `python -m app.cli --rounds 1 --local-epochs 1` from `backend/` | Passed; ran real PyTorch local updates, FedAvg, held-out evaluation, and centralized baseline. |
| `npm run build` from `frontend/` | Passed with TypeScript and Vite production build. |
| `docker compose --env-file .env.example config --quiet` | Passed. |

## Docker Compose acceptance

The full stack built and started with Docker Compose. PostgreSQL 18, backend, frontend, and three distinct worker containers were observed healthy. Alembic applied migration `0001_initial`; `alembic current` returned that revision as head. Backend health returned HTTP 200, and the frontend returned HTTP 200.

| Scenario | Result |
| --- | --- |
| Normal one-round experiment with all workers available | `COMPLETED`; accepted worker set contained worker-1, worker-2, and worker-3. |
| Two workers available, third stopped | `COMPLETED` with accepted quorum of two workers. |
| Only one worker available, other two stopped | `FAILED`; round error `QUORUM_NOT_REACHED`; experiment reported that fewer than two valid workers responded before timeout. |
| Completed experiment exports | Model and report endpoints returned HTTP 200 with non-empty JSON files. Report contained dataset/split metadata, worker partition summaries, round metrics, baseline metrics, accepted worker IDs, and artifact metadata. |
| Backend restart with completed history | Backend health recovered and all four stored experiment records remained available. |
| Backend restart during a RUNNING experiment | Startup reconciliation marked the experiment `FAILED` with reason `Backend restarted while the experiment was in progress...`. |
| Final service state | PostgreSQL, backend, frontend, and all three workers were running; database and application health checks passed. |

## Notes and known limitations

- The first CUDA-enabled PyTorch image build timed out while downloading an 865 MB wheel. The backend and worker images now use the CPU wheel (`torch==2.7.0+cpu`) and pip's extended download timeout; the Compose build completed successfully.
- An initial live run accepted two workers because the coordinator cancelled the third request as soon as quorum was reached. The coordinator now collects all configured worker responses through the round deadline; a repeated live run accepted all three workers.
- The first pytest invocation could not create pytest's default temporary directory due to host ACLs. Running with a workspace-local `--basetemp=.tmp-pytest` and cache provider disabled passed all 30 tests.
- Browser-level automated tests are not included. The frontend TypeScript/Vite build and live HTTP serving were verified.
- The application is intended for local educational use. It has no authentication and does not claim formal privacy guarantees.
