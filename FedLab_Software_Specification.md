# FedLab --- Software Specification

**Document type:** Software Requirements Specification (SRS)\
**Product:** FedLab --- Federated Learning Experiment Platform\
**Version:** 1.1\
**Status:** Baseline specification for implementation by an AI coding
agent

## 1. Purpose and instructions for the implementation agent

Build a runnable full-stack web application that demonstrates real
federated learning across three isolated worker containers. The
application must not merely simulate training in the browser or in one
shared process. Local model training must occur in separate worker
processes/containers, each using its own local training partition. A
coordinator must aggregate accepted model parameters using Federated
Averaging (FedAvg).

Treat this document as the source of truth. Implement in small,
verifiable increments. Do not silently omit requirements, replace real
training with mock values, or add infrastructure that is out of scope.
When a detail is not specified, choose the simplest maintainable
solution, document the decision, and keep the public behavior
consistent.

## 2. Product overview

FedLab is a local-first educational web platform for creating, running,
monitoring, comparing, and exporting machine-learning experiments using
federated learning.

The first release demonstrates: 1. A user configures an experiment in a
web UI. 2. The backend starts a federated training job. 3. Three
independent Docker worker containers train a shared MLP model using
separate local data partitions. 4. Workers return model parameters and
sample counts, not raw training rows. 5. The coordinator applies FedAvg
to updates received from at least two workers. 6. The global model is
evaluated against a held-out test set. 7. A centralized baseline MLP is
trained on the union of the local training partitions and evaluated on
the same test set. 8. The UI displays round-by-round metrics and worker
statuses. 9. The user downloads the final model artifact and a report.

This is an educational demonstrator, not a production privacy, security,
or large-scale ML platform.

### 2.1 Correspondence to the coursework topic

The topic is «Разработка распределённой платформы для обучения моделей
машинного обучения с федеративным подходом». This specification satisfies
it through independent training services, network exchange of model
parameters, coordinator-driven rounds, weighted FedAvg, local data
partitions, persistent monitoring, and reproducible experiments.
Containers on one host demonstrate a distributed architecture; they do
not establish multi-host scalability or fault tolerance of the coordinator.

The dataset provisioning stage is trusted and centralized in this educational
release: the coordinator loads the public dataset, fits the scaler and
writes each worker's partition. It also trains the centralized baseline.
Consequently it has access to the full training data. Only the federated
training protocol avoids transmitting raw examples from workers. Do not
describe this setup as data confidentiality from the coordinator or as
independent organizations retaining exclusive ownership of source data.
Those guarantees require a different provisioning and baseline design.

## 3. Goals and success outcomes

### 3.1 Goals

-   Demonstrate a real federated training cycle.
-   Keep raw training examples within the worker container that owns the
    partition.
-   Make the coordination and aggregation logic understandable and
    testable.
-   Demonstrate Non-IID data partitioning.
-   Compare federated training with a centralized baseline under
    controlled conditions.
-   Provide an understandable browser-based workflow.
-   Make the system reproducible with fixed random seeds and documented
    configuration.
-   Run the entire application locally using Docker Compose.

### 3.2 Non-goals

-   Authentication, accounts, roles, or multi-tenant isolation.
-   Kubernetes, cloud orchestration, multi-host deployment, or
    production high availability.
-   Arbitrary user-uploaded datasets or arbitrary model architectures.
-   Distributed secure aggregation, differential privacy, homomorphic
    encryption, or a claim of formal privacy guarantees.
-   Automatic resume from checkpoints after backend restart.
-   Real-time push transport; the UI uses REST polling.
-   Multiple concurrent experiments in the first version unless
    implementation is proven safe and the feature is explicitly added
    later.
-   Production-scale artifact storage, model registry, or advanced
    experiment scheduling.

## 4. Fixed technology choices

Use the following stack unless a dependency is demonstrably
incompatible: - Frontend: React + TypeScript, Vite. - UI styling: a
maintainable CSS approach; avoid unnecessary component-library
complexity. - Charts: a React-compatible chart library or simple
accessible SVG charts. - Backend: Python + FastAPI, Pydantic, SQLAlchemy
2.x, Alembic. - ML: PyTorch, NumPy, scikit-learn for dataset
loading/preprocessing/metrics where appropriate. - Database:
PostgreSQL. - Worker execution: three separate worker containers,
orchestrated with Docker Compose. - Worker communication: HTTP/JSON
control messages plus a well-defined representation for model state
tensors. Use a simple safe encoding for tensor payloads (for example,
numeric arrays encoded as JSON for this small model, or a documented
binary format). Do not use unsafe general-purpose pickle deserialization
across a network boundary. - Artifact storage: a mounted Docker volume
with server-generated paths; database stores metadata and relative
paths. - Tests: pytest for backend/ML; a suitable frontend test
framework; integration tests for API and worker protocol. - API
documentation: FastAPI OpenAPI docs.

Pin compatible dependency versions and commit lockfiles where the chosen
package manager supports them.

## 5. Users and primary user journey

There is one user type: an unauthenticated local operator using the
application in a browser.

Primary journey: 1. Open the dashboard. 2. Create an experiment using
supported settings. 3. Review the data partition summary and selected
configuration. 4. Start the experiment. 5. Observe experiment status,
current round, worker statuses, and metric charts. 6. Review final
federated and centralized metrics. 7. Download the final model and
report. 8. Return to the experiment list to inspect history.

## 6. Dataset and machine-learning contract

### 6.1 Dataset

Use the Breast Cancer Wisconsin Diagnostic dataset available through a
stable scikit-learn dataset loader. It is a binary classification
dataset with numeric features. Document the exact loader and
target-label mapping used.

Do not download a fresh copy on every worker startup if it can be
prepared once deterministically. The backend prepares a fixed train/test
split and assigns only training partitions to workers. The held-out test
set is not sent to workers.

### 6.2 Split order and leakage prevention

1.  Load the dataset.
2.  Create a deterministic stratified train/test split using a fixed
    seed.
3.  Fit preprocessing only on the training set.
4.  Apply the same preprocessing transform to all worker partitions and
    the held-out test set.
5.  Split the transformed training set into three Non-IID worker
    partitions.
6.  Store or deterministically regenerate partition metadata.

The test set must never be included in local training or centralized
baseline training.

### 6.3 Non-IID partitioning

Implement a deterministic, documented label-skew partitioner. The worker
partitions should have intentionally different class proportions while
preserving enough examples of each class to allow local training. Each
training example must belong to exactly one worker partition; no example
may be duplicated between partitions.

Provide a summary for each worker: - worker ID; - number of training
examples; - class counts or proportions; - partition seed and strategy.

If the chosen partition algorithm cannot satisfy the minimum class-count
constraints for a seed, fail clearly or use a documented deterministic
fallback. Do not silently revert to IID.

### 6.4 Model

Use a small PyTorch multilayer perceptron (MLP) for binary
classification. The architecture must be identical on every worker and
in the centralized baseline. Keep the architecture small enough for
CPU-only development machines.

Recommended baseline design: - input dimension derived from dataset
feature count; - one or two hidden layers with a documented
activation; - one output logit; - `BCEWithLogitsLoss` or another clearly
justified binary-classification loss; - sigmoid applied only when
converting logits to probabilities for inference/metrics.

Keep architecture construction in one shared, tested module so workers
and baseline cannot drift.

### 6.5 Local training

Each worker receives: - experiment ID; - round number; - a unique
job/request ID; - global model state; - local epoch count; - learning
rate; - batch size; - random seed; - an explicit timeout/deadline if
applicable.

Each worker: 1. validates the request and model-state schema; 2. loads
only its assigned local partition; 3. initializes the same model
architecture; 4. applies the received global state; 5. trains for the
configured local epochs; 6. returns updated model parameters, number of
examples actually used, local loss/diagnostic information, and a
structured status; 7. does not return raw training records.

A worker must not reuse a prior round's local model unless it first
loads the current global state for the new round. The default algorithm
is the standard FedAvg local update pattern: every round starts from the
latest global weights.

### 6.6 FedAvg aggregation

For accepted workers (S_t), aggregate each parameter tensor using the
sample-count-weighted mean:

`global_next = sum((n_k / sum(n_j for j in S_t)) * local_state_k for k in S_t)`

Requirements: - use only valid worker responses from the current
experiment and round; - use only accepted workers when calculating the
denominator; - validate matching state-dictionary keys, shapes, dtypes,
and finite numeric values; - reject duplicate responses for a
worker/round; - never include a missing worker's stale weights; - fail
the round if fewer than two valid workers respond before the configured
timeout; - record exactly which workers were included in the
aggregate; - unit-test the weighted result against a small
hand-calculated example.

### 6.7 Evaluation metrics

Evaluate the global federated model after each successful round on the
same held-out test set. Record: - binary cross-entropy loss; -
accuracy; - precision; - recall; - F1-score.

Use an explicit, documented positive class. Handle undefined
precision/recall/F1 safely and consistently (for example, use a
documented zero-division policy). Persist metric values as numeric
values, not formatted strings.

Train the centralized baseline on the union of the worker training
partitions. Use the same model architecture, preprocessing, held-out
test set, and a documented training budget. Store baseline metrics
separately and show them beside the final federated metrics. Do not
imply that either approach must win.

## 7. Experiment configuration and lifecycle

### 7.1 Configurable fields

Expose only supported, validated settings: - experiment name; - number
of communication rounds; - local epochs per round; - learning rate; -
batch size; - random seed; - worker-response timeout in seconds.

The number of workers is fixed at three in version 1. Dataset and model
are fixed to the specified options, although they may be displayed as
read-only values in the UI.

Provide sensible defaults in a centralized configuration schema. Define
explicit minimum and maximum values and use the same constraints in
frontend validation and backend validation. The backend is
authoritative.

### 7.2 Experiment states

Use a documented state machine: - `CREATED`: persisted, not started. -
`QUEUED`: accepted for execution but not yet running. - `RUNNING`:
baseline/federated work is in progress. - `COMPLETED`: all required work
and exports are complete. - `FAILED`: unrecoverable error prevented
completion. - `CANCELLED`: only if cancellation is implemented in
version 1; otherwise omit the UI control and state.

Do not report `COMPLETED` before the baseline, final metrics, and
required artifacts are available. Store a failure reason suitable for
display without exposing internal stack traces.

### 7.3 Round states

Use `RUNNING`, `COMPLETED`, and `FAILED`. A round record must include: -
experiment ID; - round index; - start and end timestamps; - status; -
responding worker IDs; - accepted worker IDs; - per-round global
evaluation metrics; - optional error code/message.

### 7.4 Worker states

Use a small explicit set, such as `IDLE`, `TRAINING`, `RESPONDED`,
`TIMEOUT`, and `ERROR`. Include last-seen time if practical. A status is
a view of the current experiment/round, not a claim of permanent worker
health.

### 7.5 Failure and restart policy

-   If at least two valid workers respond before timeout, aggregate
    their updates and continue.
-   If fewer than two valid workers respond, fail the round and
    experiment with a clear reason.
-   Invalid model updates do not count toward quorum.
-   A backend restart does not resume in-progress training.
-   On startup, mark persisted `QUEUED` or `RUNNING` experiments from a
    previous process as interrupted/failed with an explanatory reason.
    Keep their historical records and metrics.
-   A user can create a new experiment and run it from the beginning.
-   Avoid stale background tasks modifying an experiment after it has
    become terminal.

### 7.6 Concurrency

The in-process execution lock requires exactly one backend process and
one backend replica. Multiple Uvicorn workers or coordinator replicas
require database-level exclusion and an explicit job ownership design.
CPU-bound preparation, evaluation and baseline training must not run on
the asynchronous API event loop, so polling remains responsive.

For version 1, support at most one active experiment at a time unless
safe concurrency is implemented and tested. Enforce this on the backend,
not only by disabling the UI button. Return a clear conflict response
when another run is active.

## 8. Functional requirements

-   FR-01: Create an experiment with validated configuration.
-   FR-02: List experiments, newest first, with state and timestamps.
-   FR-03: Retrieve experiment details, configuration, and failure
    reason.
-   FR-04: Start a persisted experiment asynchronously; the HTTP request
    must not wait for training completion.
-   FR-05: Display three worker statuses and local partition summaries.
-   FR-06: Run real local training in separate worker containers.
-   FR-07: Apply sample-count-weighted FedAvg to valid responses.
-   FR-08: Enforce a minimum quorum of two valid workers per round.
-   FR-09: Fail cleanly when quorum is not reached before timeout.
-   FR-10: Evaluate the global model after each successful round.
-   FR-11: Train and evaluate a centralized baseline on the same
    train/test split.
-   FR-12: Persist experiment state, round history, and metrics.
-   FR-13: Refresh the UI via REST polling every 2--3 seconds while work
    is active.
-   FR-14: Display federated metric history and baseline comparison.
-   FR-15: Export the final federated model artifact.
-   FR-16: Export a report containing configuration, partition summary,
    round metrics, baseline metrics, final metrics, and errors if any.
-   FR-17: Show clear validation and runtime errors.
-   FR-18: Preserve completed experiment history after backend restart.
-   FR-19: Never claim interrupted experiments completed successfully.
-   FR-20: Provide a reproducible Docker Compose startup and shutdown
    workflow.

## 9. Non-functional requirements

### 9.1 Correctness

-   FedAvg and preprocessing must be covered by deterministic unit
    tests.
-   The same configuration and seed should reproduce the same
    partitioning and produce reasonably repeatable results on the same
    software/hardware setup. Do not promise bit-for-bit determinism
    unless all nondeterministic operations are controlled.
-   API responses must conform to documented Pydantic schemas.

### 9.2 Usability

-   Use clear labels and explain key terms briefly in the UI.
-   Show loading, empty, success, and error states.
-   Validate form fields and display actionable messages.
-   Charts must have legends, axis labels, and readable values.
-   The application must be usable at common laptop and desktop sizes.

### 9.3 Maintainability

-   Separate API, orchestration, aggregation, ML, persistence,
    reporting, and UI responsibilities.
-   Avoid giant files and circular imports.
-   Centralize configuration defaults and enums.
-   Use type hints and meaningful names.
-   Include setup instructions and architecture notes.

### 9.4 Security and safety

-   No authentication is required because the target is local
    educational use. Document this limitation.
-   Do not expose the service publicly by default; bind development
    ports for local use and document that deployment beyond localhost
    requires additional security work.
-   Validate all request payloads and worker responses.
-   Use bounded request sizes and numeric tensor limits.
-   Do not deserialize arbitrary untrusted pickle data from workers or
    users.
-   Prevent path traversal in artifact endpoints; only serve
    server-generated paths associated with the requested experiment.
-   Do not log raw training rows or full tensor payloads.
-   Never claim that federated learning alone guarantees privacy.

### 9.5 Performance

-   The fixed dataset and small MLP should be suitable for CPU-only
    local execution.
-   UI polling should be every 2--3 seconds during active work and
    should slow or stop after a terminal state.
-   Avoid fetching large model tensors in status endpoints.
-   Store metric histories separately from bulky artifacts.

## 10. Architecture and deployment

### 10.1 Docker Compose services

Expected services: - `frontend`: React/Vite production or documented
development server. - `backend`: FastAPI API and coordinator. - `db`:
PostgreSQL. - `worker-1`, `worker-2`, `worker-3`: same worker image with
distinct worker IDs and partition assignment. - optional one-shot
initialization/migration service if it simplifies reliable startup.

Use Compose service DNS names for internal communication. Do not
hardcode container IP addresses. Use health checks and dependency
conditions where appropriate, but still handle temporary unavailability
in application logic.

### 10.2 Data and artifact volumes

-   Persist PostgreSQL data in a named volume.
-   Persist artifacts in a named volume mounted only where needed.
-   Never store artifacts inside an ephemeral container layer as the
    only copy.
-   Provide a clear way to reset local development data, with a warning
    that reset deletes experiments and artifacts.

### 10.3 Suggested repository layout

``` text
fedlab/
├── README.md
├── docker-compose.yml
├── .env.example
├── .gitignore
├── frontend/
│   ├── package.json
│   ├── src/
│   │   ├── api/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── hooks/
│   │   ├── types/
│   │   └── utils/
│   └── tests/
├── backend/
│   ├── pyproject.toml
│   ├── alembic.ini
│   ├── alembic/
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   ├── core/
│   │   ├── db/
│   │   ├── models/
│   │   ├── schemas/
│   │   ├── experiments/
│   │   ├── coordinator/
│   │   ├── aggregation/
│   │   ├── ml/
│   │   ├── baseline/
│   │   ├── workers/
│   │   ├── artifacts/
│   │   └── reports/
│   └── tests/
├── worker/
│   ├── Dockerfile
│   └── app/
│       ├── main.py
│       ├── training.py
│       └── schemas.py
├── shared/
│   ├── schemas/
│   └── constants/
├── docs/
│   ├── architecture.md
│   └── api-contract.md
└── scripts/
```

Adjust this layout only when a concrete implementation reason exists.
Keep shared protocol definitions consistent across backend and worker.

## 11. API contract

Exact paths may be adjusted before implementation, but equivalent
capabilities are mandatory. Use versioned or consistently organized
routes.

  ---------------------------------------------------------------------------------------
  Method                  Example route                           Purpose
  ----------------------- --------------------------------------- -----------------------
  `GET`                   `/api/health`                           Liveness/readiness
                                                                  information without
                                                                  secrets

  `GET`                   `/api/experiments`                      List experiments

  `POST`                  `/api/experiments`                      Create experiment

  `GET`                   `/api/experiments/{id}`                 Details, status,
                                                                  current round

  `POST`                  `/api/experiments/{id}/start`           Start asynchronously

  `GET`                   `/api/experiments/{id}/rounds`          Round history

  `GET`                   `/api/experiments/{id}/metrics`         Metric series and
                                                                  baseline comparison

  `GET`                   `/api/experiments/{id}/nodes`           Current node/partition
                                                                  status

  `GET`                   `/api/experiments/{id}/export/model`    Download final model

  `GET`                   `/api/experiments/{id}/export/report`   Download report
  ---------------------------------------------------------------------------------------

API rules: - Use appropriate HTTP status codes and a consistent error
body. - Validate IDs, configuration bounds, and state transitions. -
`POST start` returns quickly with the accepted state. - Starting a
non-created experiment returns a clear conflict. - Starting while
another experiment is active returns a clear conflict. - Exports are
available only when the required artifact exists. - List and status
endpoints must not include model tensor payloads. - Include a stable
experiment ID and timestamps in responses.

## 12. Persistence model

Use SQLAlchemy models and Alembic migrations. A minimal schema should
include:

### `experiments`

-   `id` (UUID primary key)
-   `name`
-   `status`
-   `config_json` or normalized config columns
-   `created_at`, `started_at`, `finished_at`
-   `current_round`
-   `failure_reason`
-   `seed`
-   `final_model_path`
-   `report_path`

### `rounds`

-   `id` (UUID or integer primary key)
-   `experiment_id` (foreign key)
-   `round_number`
-   `status`
-   `started_at`, `finished_at`
-   `accepted_worker_ids`
-   `responding_worker_ids`
-   `metrics_json`
-   `error_code`, `error_message`
-   unique constraint on `(experiment_id, round_number)`

### `worker_runs` (or equivalent)

-   `id`
-   `experiment_id`
-   `round_number`
-   `worker_id`
-   `status`
-   `sample_count`
-   `started_at`, `finished_at`
-   `error_code`, `error_message`
-   unique constraint on `(experiment_id, round_number, worker_id)`

### `baseline_results`

-   `id`
-   `experiment_id`
-   `metrics_json`
-   `training_config_json`
-   `created_at`

Store numeric metrics as JSON or typed columns consistently. Prefer
typed columns for common query fields and JSON for a small extensible
metric bundle. Use transactions around state transitions and result
persistence.

## 13. UI requirements

Provide at least these screens:

### 13.1 Dashboard / experiment list

-   Product name and concise description.
-   Create experiment action.
-   Experiment table/list with name, creation time, state, current/total
    rounds, and final summary when available.
-   Empty state with a clear first action.
-   Error/loading states.

### 13.2 Create experiment

-   Experiment name.
-   Rounds, local epochs, learning rate, batch size, seed, timeout.
-   Read-only labels for dataset, model, worker count, and partition
    strategy.
-   Inline validation and a summary before creation.
-   Explain that one active experiment is supported in version 1.

### 13.3 Experiment details

-   Experiment state and current progress.
-   Current round / total rounds.
-   Three worker status cards or rows.
-   Worker partition sizes and class proportions.
-   Federated metric charts by round.
-   Centralized baseline versus final federated metrics.
-   Failure reason and failed round details when applicable.
-   Export buttons enabled only when files are available.

### 13.4 Visual and interaction quality

-   Responsive layout for laptop and desktop widths.
-   Semantic headings, labels, keyboard focus indicators, and accessible
    form errors.
-   Do not use color as the only status indicator.
-   Format numeric metrics consistently and avoid fake/demo metrics in
    production views.
-   Clearly distinguish local worker training metrics from global test
    metrics.

## 14. Reporting and artifact format

### 14.1 Model artifact

Provide a versioned artifact format that includes: - model state
dictionary; - architecture/config metadata; - feature order and
preprocessing metadata; - target label mapping; - library/version
metadata where useful; - experiment ID and seed.

Use a safe format such as a documented state-dictionary-based
checkpoint. Do not rely on arbitrary object pickling for user-provided
files.

### 14.2 Report

A JSON report is sufficient for the first release; an optional CSV
summary may be added if low effort. The report must include: -
experiment ID/name and timestamps; - configuration and random seeds; -
dataset description and train/test counts; - per-worker partition sizes
and class proportions; - per-round accepted workers and metrics; - final
federated metrics; - centralized baseline metrics; - any failures or
timeouts; - artifact version and creation time.

The report must be downloadable through the browser and valid JSON if
JSON is chosen.

## 15. Testing requirements

### 15.1 Unit tests

-   Non-IID partitioner is deterministic for a fixed seed.
-   Every training row is assigned exactly once.
-   Partitions are intentionally non-IID and preserve required class
    representation.
-   Preprocessing is fit on training data only.
-   MLP output shape and loss are correct.
-   FedAvg weighted average is correct.
-   FedAvg rejects mismatched tensor keys/shapes, non-finite values,
    invalid counts, duplicate workers, and empty input.
-   Metric calculation follows the documented positive-class convention.
-   Experiment state transitions reject invalid transitions.
-   Export path resolution prevents path traversal.

### 15.2 Integration tests

-   Create experiment and retrieve it through API.
-   Start an experiment asynchronously.
-   Complete a small experiment with all three workers.
-   Complete a round with exactly two valid workers.
-   Fail a round when only one valid worker responds.
-   Handle worker timeout and malformed response.
-   Persist round metrics and baseline results.
-   Download and parse the report.
-   Download the model artifact and load it through the application's
    supported safe loading path.
-   Mark in-progress experiments interrupted after simulated backend
    restart.

### 15.3 Frontend tests

-   Form validation and error rendering.
-   Polling starts while active and stops after terminal status.
-   Dashboard displays loading, empty, failed, and completed states.
-   Metric charts handle missing or partial data.
-   Export controls are disabled when artifacts do not exist.

### 15.4 End-to-end acceptance scenario

1.  Start the full stack using Docker Compose.
2.  Open the frontend.
3.  Create an experiment with a small number of rounds.
4.  Start it.
5.  Observe three worker states and progress updates.
6.  Confirm the number of completed rounds matches the configuration.
7.  Confirm federated and baseline metrics use the same test set.
8.  Download the report and model.
9.  Run a controlled worker failure and verify quorum behavior.
10. Verify completed experiment history remains available after
    restarting the backend.

## 16. Observability and error handling

When restart reconciliation or a coordinator exception terminates an
experiment, also close its RUNNING rounds as FAILED and its TRAINING
worker records as ERROR, recording finish timestamps and error codes.
Previously completed rounds and responded workers remain historical facts.

-   Use structured application logs with experiment ID, round number,
    and worker ID.
-   Do not log raw records, secrets, or full model tensors.
-   Expose a health endpoint.
-   Return user-safe error messages while retaining detailed diagnostics
    in server logs.
-   Give each worker request a correlation/job ID.
-   Ensure timeout, worker error, invalid update, aggregation error, and
    artifact-write error are distinguishable.
-   Use bounded retries only for safe idempotent operations. Do not
    blindly retry training requests if doing so can double-count a
    worker update.

## 17. Documentation deliverables

The repository must include: - `README.md` with prerequisites, startup,
shutdown, migrations, tests, troubleshooting, and reset instructions. -
`.env.example` containing names and safe example values only. -
`docs/architecture.md` with component responsibilities and data flow. -
`docs/api-contract.md` or generated OpenAPI documentation. - A
description of Non-IID partitioning and FedAvg. - A clear limitation
statement about privacy and single-host Docker deployment. - A
reproducible demonstration procedure.

## 18. Definition of Done

The first release is complete only when: - all services build and start
using the documented Docker Compose command; - database migrations run
successfully; - real training runs in three separate worker
containers; - the coordinator uses correct weighted FedAvg; - the
two-worker quorum and one-worker failure scenarios pass tests; -
test-set isolation and preprocessing consistency are verified; -
centralized baseline results are computed and shown; - the UI refreshes
using REST polling and displays real persisted data; - the final model
and report are downloadable and validated; - backend restart does not
mislabel interrupted jobs as completed; - tests pass and the README
allows another developer to reproduce the demo.

## 19. Implementation-agent working rules

-   Start by inspecting the repository and reporting what already
    exists.
-   Do not overwrite existing user work without explaining the change.
-   Before large changes, provide a short implementation plan.
-   Work in small vertical slices and run relevant tests after each
    slice.
-   Keep the app runnable at the end of each milestone.
-   Never use mock metrics in the actual training workflow. Mocks are
    allowed only in isolated tests.
-   Do not claim a requirement is complete without pointing to
    implementation and test evidence.
-   If a requirement is blocked, explain the blocker and propose the
    smallest compliant alternative.
-   Update documentation whenever behavior, API contracts, or setup
    steps change.
