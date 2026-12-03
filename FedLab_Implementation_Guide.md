# FedLab --- Step-by-Step Implementation Guide for an AI Coding Agent

**Document type:** Implementation playbook\
**Companion specification:** `FedLab_Software_Specification.md`\
**Version:** 1.1

## How to use this guide

Give this guide and the companion specification to the AI coding agent
together. Ask the agent to execute the phases in order. The agent should
not attempt to generate the whole project in one giant change. Each
phase has concrete outputs, checks, and exit criteria.

The specification defines **what** the system must do. This guide
defines **how to implement it incrementally**.

## Global rules for the agent

1.  Inspect the repository before changing anything.
2.  If files already exist, summarize the current structure and preserve
    working code unless a change is necessary.
3.  Keep all real training logic in Python/PyTorch. Never fake training
    progress or metrics in the actual app.
4.  Build and test the algorithm before building the UI.
5.  Use three distinct worker containers. Three Python objects in one
    process do not satisfy the architecture requirement.
6.  Keep the held-out test set away from all worker training code.
7.  Fit preprocessing only on the training set and reuse the fitted
    transform everywhere.
8.  Use a single source of truth for model architecture, protocol
    schemas, configuration bounds, and status values.
9.  Keep commits or logical changes small. At the end of every phase,
    list changed files, commands run, test results, known limitations,
    and the next phase.
10. Do not proceed past a failing gate without fixing it or explicitly
    documenting why it is blocked.

------------------------------------------------------------------------

# Phase 0 --- Repository reconnaissance and implementation plan

For an existing implementation, audit all phases and repair failed gates;
do not recreate the skeleton or stop after Phase 1. Historical verification
reports are evidence of earlier runs, not proof of the current checkout.
Record unavailable checks explicitly.

## Step 0.1: Inspect the workspace

-   List the repository root and existing files.
-   Detect whether a frontend, backend, Docker setup, tests, or
    documentation already exist.
-   Identify the package managers and current versions.
-   Do not delete or regenerate the repository before understanding it.

## Step 0.2: Compare the repository with the specification

Create a short checklist with columns `Requirement`,
`Existing implementation`, `Gap`, and `Planned action`. If the
repository is empty, say so and use the suggested structure from the
specification.

## Step 0.3: Establish development conventions

-   Use Python type hints.
-   Use Pydantic request/response schemas.
-   Use SQLAlchemy 2.x and Alembic for persistence.
-   Use React function components and TypeScript types.
-   Centralize environment configuration.
-   Add formatting/linting only where useful; do not spend a phase
    polishing tools instead of functionality.

## Exit gate

The agent provides a brief repository assessment and phase plan. No
application behavior is changed yet.

------------------------------------------------------------------------

# Phase 1 --- Create the repository skeleton and local developer workflow

## Step 1.1: Create top-level structure

Create: - `frontend/` - `backend/` - `worker/` - `shared/` - `docs/` -
`scripts/`

Add root `README.md`, `.gitignore`, `.env.example`, and
`docker-compose.yml`.

## Step 1.2: Define environment variables

At minimum, document: - database host, port, name, username, password; -
backend database URL; - artifact directory; - worker URLs or service
names; - worker identity; - worker timeout defaults; - frontend API base
URL.

Use safe local defaults. Do not commit real secrets. For Compose, use
service DNS names such as `worker-1`, not container IP addresses.

## Step 1.3: Add minimal service health endpoints

-   Backend exposes `/api/health`.
-   Each worker exposes a simple health endpoint.
-   The health response must not contain secrets.
-   Configure Docker health checks if appropriate.

## Step 1.4: Add a first Compose file

Start with the smallest stack that builds: - PostgreSQL; - backend; -
frontend; - three workers.

It is acceptable for the UI to be a placeholder at this phase, but it
must not pretend that a real experiment has run.

## Step 1.5: Verify basic startup

Run the documented Compose build and startup commands. Check logs and
health endpoints. Fix port conflicts, missing environment variables, and
dependency issues.

## Exit gate

All containers build, the backend and workers answer health checks, and
the frontend can load.

------------------------------------------------------------------------

# Phase 2 --- Dataset preparation and reproducibility

## Step 2.1: Implement a dataset module

Create a module responsible for: - loading Breast Cancer Wisconsin
Diagnostic data through scikit-learn; - defining the target label
convention; - splitting train/test deterministically; - fitting
preprocessing on the training subset only; - transforming train and test
data; - returning metadata and arrays/tensors.

Do not put dataset-loading logic separately in three unrelated files.

## Step 2.2: Create a deterministic split

-   Use a stratified train/test split.
-   Fix the random seed.
-   Ensure the split happens before worker partitioning.
-   Keep the test set in the coordinator/backend evaluation path, not in
    worker containers.

## Step 2.3: Implement preprocessing

-   Fit the scaler on the training data only.
-   Apply the same scaler to every worker partition and the test set.
-   Persist the preprocessing metadata needed for inference.
-   Ensure feature order remains unchanged.

## Step 2.4: Implement label-skew Non-IID partitioning

Create a function with an explicit contract, for example:

`partition_training_data(X_train, y_train, num_workers=3, seed=..., strategy="label_skew")`

The function should: - assign every training row to exactly one
worker; - make worker class proportions measurably different; - preserve
enough examples of each class for local training; - be deterministic for
a fixed seed; - return partition metadata alongside arrays.

Avoid a vague implementation that calls a random split "Non-IID." Define
a specific algorithm, such as sorted-by-label allocation followed by
controlled allocation of class-specific slices. Shuffle within each
class with a fixed seed before assigning slices to avoid ordering
artifacts.

## Step 2.5: Add partition diagnostics

Return: - worker ID; - sample count; - per-class counts; - per-class
proportions; - seed and partition strategy.

## Step 2.6: Write tests before proceeding

Test: - repeatability with the same seed; - different outcomes with a
different seed where expected; - no duplicate rows between partitions; -
union of partitions equals the training set; - no test row appears in
any worker partition; - worker class proportions differ by the
documented threshold; - every worker has required class representation.

## Exit gate

A command-line script can load the data, print partition summaries, and
pass all dataset tests without starting the web server.

------------------------------------------------------------------------

# Phase 3 --- MLP and local training in one process

This phase proves the ML implementation before adding networking.

## Step 3.1: Define one canonical MLP

Create a model factory used by: - local worker training; - global model
initialization; - centralized baseline training; - model loading for
inference.

Keep input dimensions and architecture configuration explicit. Ensure
every model instance has the same state-dictionary keys and tensor
shapes.

## Step 3.2: Implement local training as a pure service

Create a function that accepts: - model state; - local `X` and `y`; -
local epochs; - learning rate; - batch size; - seed.

It returns: - updated state dictionary; - number of training examples
used; - local loss/diagnostics; - duration; - structured result.

Do not return the raw training set. Do not mutate a global singleton
model shared across workers.

## Step 3.3: Define inference and metric calculation

Implement one evaluation function that returns numeric: - loss; -
accuracy; - precision; - recall; - F1-score.

Use the documented positive class and zero-division policy. Test edge
cases where a model predicts only one class.

## Step 3.4: Implement FedAvg separately

Create a function with a narrow input contract: - a list of validated
model state dictionaries; - one positive sample count per state; -
worker IDs or equivalent metadata.

Return a new global state dictionary. Do not mutate the input states.

Validate: - at least two accepted updates; - identical keys and
shapes; - compatible tensor dtypes; - finite values; - positive sample
counts; - no duplicate worker IDs.

Write a hand-calculated test with two or three tiny tensors. Verify
exact expected weighted values.

## Step 3.5: Implement the training loop

The in-process prototype should: 1. initialize the global model; 2.
train one copy locally for each partition; 3. aggregate updates with
FedAvg; 4. evaluate the new global model on the test set; 5. record
metrics; 6. repeat for a small configured number of rounds.

This prototype is a development harness, not the final distributed
architecture.

## Step 3.6: Implement the centralized baseline

-   Concatenate the three worker training partitions in the original
    train split.
-   Train the same MLP architecture on that union.
-   Use the same preprocessor and held-out test set.
-   Define and document the baseline training budget.
-   Record metrics in the same schema as federated metrics.

Do not compare against a baseline trained on the test set.

## Exit gate

A CLI script runs a complete small federated experiment and baseline
comparison. Tests prove FedAvg correctness, train/test isolation, metric
behavior, and deterministic partitioning.

------------------------------------------------------------------------

# Phase 4 --- Define and test the worker protocol

## Step 4.1: Choose a simple transport

Use HTTP between coordinator and worker containers. Avoid adding a
message broker in version 1.

## Step 4.2: Define request and response schemas

Each training request should include: - protocol version; - experiment
ID; - round number; - job/request ID; - model architecture version; -
model state payload; - local epochs; - learning rate; - batch size; -
seed.

Each response should include: - protocol version; - experiment ID; -
round number; - job/request ID; - worker ID; - status; - sample count; -
updated state payload; - local loss/diagnostics; - duration; -
structured error code/message when unsuccessful.

Reject mismatched experiment IDs, rounds, protocol versions, and job
IDs.

## Step 4.3: Encode model state safely

The model is small, but still define a deliberate wire format: -
represent each tensor with its key, shape, dtype, and numeric values;
or - use a bounded binary format with an explicit schema.

Do not accept arbitrary pickle payloads over HTTP. Enforce payload size
and tensor dimension limits. Check that every received number is finite.

## Step 4.4: Implement worker endpoints

Each worker service should provide: - health endpoint; - partition
metadata endpoint, if useful for the UI; - local training endpoint.

Worker identity must come from configuration, not be trusted from the
request body alone. A worker should reject requests that attempt to
select a different partition.

## Step 4.5: Test protocol behavior

Test valid requests, invalid schema, mismatched round IDs, invalid
tensor keys/shapes, non-finite values, training exceptions, and repeated
job IDs.

## Exit gate

A standalone backend script can send a training request to each worker
container and receive valid updates from all three.

------------------------------------------------------------------------

# Phase 5 --- Implement the coordinator and quorum policy

## Step 5.1: Define the round state machine

Represent the current experiment, round number, deadline, worker jobs,
accepted updates, and terminal state explicitly.

Do not use scattered booleans such as `is_running`, `done`, and `failed`
that can contradict each other.

## Step 5.2: Start one round

-   Generate a unique job ID for each worker request.
-   Send the same global model state to all three workers.
-   Set a deadline using the configured timeout.
-   Track each worker response independently.
-   Prevent a response from a prior round from being accepted.

## Step 5.3: Enforce quorum

-   Two or three valid responses before deadline: aggregate those
    accepted updates.
-   Zero or one valid response before deadline: fail the round.
-   Invalid responses do not count toward quorum.
-   Late responses are ignored for aggregation and logged as late.
-   Record the exact accepted worker set and its sample counts.

If the implementation uses concurrent HTTP calls, use bounded timeouts
and cancellation/cleanup. Do not block the entire API process while
waiting synchronously for the full training job.

## Step 5.4: Aggregate and evaluate

After quorum is reached: 1. validate updates; 2. calculate FedAvg using
accepted sample counts only; 3. replace the global state; 4. evaluate
the global state on the held-out test set; 5. persist the round and
metrics; 6. start the next round if no terminal condition has occurred.

## Step 5.5: Handle failures

Distinguish: - worker connection failure; - timeout; - worker-reported
training failure; - invalid update; - aggregation failure; - evaluation
failure; - persistence failure.

Each should produce a user-safe error and detailed structured logs. Do
not silently continue after an invalid aggregation.

## Step 5.6: Prevent duplicate updates

Use `(experiment_id, round_number, worker_id)` as a unique logical key.
Accept at most one response per worker per round. Ignore or reject
duplicate submissions.

## Exit gate

Integration tests prove all-three-worker success, two-worker quorum
success, one-worker failure, timeout, stale response rejection, and
correct accepted-worker weighting.

------------------------------------------------------------------------

# Phase 6 --- Database models and migrations

## Step 6.1: Configure SQLAlchemy

Create a database session dependency and a clear transaction boundary.
Keep DB access out of ML utility functions where practical.

## Step 6.2: Implement core tables

Implement the `experiments`, `rounds`, `worker_runs`, and
`baseline_results` tables from the specification. Add foreign keys,
indexes, uniqueness constraints, and timestamps.

## Step 6.3: Add Alembic

-   Generate an initial migration.
-   Verify migrations from an empty database.
-   Verify startup behavior when the schema is already current.
-   Do not rely on `create_all()` as the only schema management
    approach.

## Step 6.4: Persist state transitions safely

-   Create the experiment before scheduling it.
-   Persist `QUEUED` and `RUNNING` transitions.
-   Persist each round result after successful aggregation/evaluation.
-   Persist failure reason and finish time on terminal failure.
-   Avoid holding a database transaction open during long model
    training.

## Step 6.5: Implement restart reconciliation

On backend startup: - find experiments persisted as `QUEUED` or
`RUNNING` from a prior process; - mark them interrupted/failed with a
clear reason; - do not resume their training; - preserve completed
experiments and their artifacts.

## Exit gate

Migrations work on a clean database, API integration tests can create
and query experiments, and restart reconciliation is tested.

------------------------------------------------------------------------

# Phase 7 --- Artifact storage and report generation

## Step 7.1: Define a safe artifact directory

Use a configurable root directory mounted as a Docker volume. Derive
filenames from server-generated experiment IDs, not user-supplied paths.

## Step 7.2: Save the final model

Include: - model state dictionary; - architecture/config metadata; -
feature order; - preprocessing parameters; - target label mapping; -
experiment ID and seed; - relevant package/version metadata.

Use a safe state-dictionary loading path. Do not load arbitrary
executable serialized objects.

## Step 7.3: Generate the report

Create a versioned JSON schema with: - experiment metadata and config; -
dataset split sizes; - worker partition summaries; - per-round metrics
and accepted workers; - final federated metrics; - baseline metrics; -
errors/timeouts; - artifact metadata.

Validate the generated JSON before marking the experiment `COMPLETED`.

## Step 7.4: Protect artifact endpoints

-   Verify that the experiment exists.
-   Verify that the requested artifact is available.
-   Resolve only server-generated paths under the artifact root.
-   Prevent path traversal and arbitrary file reads.
-   Set sensible download filenames and content types.

## Exit gate

The model artifact can be loaded through the supported code path, the
JSON report parses and contains required fields, and API endpoints
download both artifacts.

------------------------------------------------------------------------

# Phase 8 --- REST API

## Step 8.1: Define Pydantic schemas

Create explicit request/response schemas for: - experiment creation; -
experiment list items; - experiment details; - round summaries; - worker
status; - metric history; - baseline result; - error responses.

Do not return raw ORM objects without response models.

## Step 8.2: Implement routes

Implement the routes listed in the specification. Keep route handlers
thin: validation and orchestration should live in services.

## Step 8.3: Make start asynchronous

The start endpoint should: 1. load the experiment; 2. validate its
current state; 3. enforce the one-active-experiment rule; 4. persist
`QUEUED`; 5. schedule the background orchestration; 6. return promptly
with the current status.

Do not use an HTTP request that remains open for all rounds.

## Step 8.4: Validate state transitions

Reject starting an experiment that is already running or terminal.
Return clear conflict or validation errors.

## Step 8.5: Test API semantics

Test HTTP codes, response bodies, invalid configs, nonexistent IDs,
duplicate starts, active-run conflicts, and unavailable exports.

## Exit gate

API behavior is documented in OpenAPI and integration tests pass
independently of the frontend.

------------------------------------------------------------------------

# Phase 9 --- Frontend foundation

## Step 9.1: Initialize React and TypeScript

Use Vite and create a minimal app that can call the backend health
endpoint.

## Step 9.2: Organize frontend code

Use a structure similar to: - `src/api/` for typed HTTP functions; -
`src/types/` for API types; - `src/pages/` for routes/pages; -
`src/components/` for reusable UI; - `src/hooks/` for polling and
reusable state logic; - `src/utils/` for formatting.

Keep API calls out of deeply nested presentation components.

## Step 9.3: Define types matching the API

Create TypeScript interfaces for experiment, round, worker, metrics, and
error responses. Ensure the fields and enum values match the backend
schema.

## Step 9.4: Implement shared UI states

Create reusable loading, empty, error, and status components. Do not use
fabricated experiment values to make the dashboard appear populated.

## Exit gate

Frontend builds, displays backend connectivity status, and has typed API
helpers.

------------------------------------------------------------------------

# Phase 10 --- Build the experiment dashboard and form

## Step 10.1: Experiment list

Display: - name; - creation time; - status; - current/total rounds; -
final summary when available; - action to open details.

Add loading, empty, and error states.

## Step 10.2: Create experiment form

Include: - experiment name; - number of rounds; - local epochs; -
learning rate; - batch size; - seed; - worker timeout.

Display dataset, model, worker count, and Non-IID strategy as
fixed/read-only settings. Put the constraints and defaults in one
frontend configuration module, but still rely on backend validation.

## Step 10.3: Form behavior

-   Validate required fields.
-   Validate numeric ranges.
-   Prevent double submission.
-   Show server validation messages next to the relevant fields where
    possible.
-   On success, navigate to the experiment detail page.
-   Do not start training implicitly when creating the experiment;
    creation and start are separate actions.

## Exit gate

A user can create an experiment and see it in the list; invalid values
are rejected both in the UI and backend.

------------------------------------------------------------------------

# Phase 11 --- Live experiment monitoring

## Step 11.1: Implement polling hook

Poll the experiment detail endpoint every 2--3 seconds while the state
is `QUEUED` or `RUNNING`. Fetch round metrics and worker status as
needed. Avoid duplicate overlapping requests.

## Step 11.2: Stop polling appropriately

Stop or slow polling after `COMPLETED`, `FAILED`, or `CANCELLED`. Clean
up timers when the page unmounts. Avoid browser APIs in shared
server-side code; this logic belongs in the React client.

## Step 11.3: Display progress

Show: - current round / total rounds; - experiment state; - start time
and elapsed duration where available; - status of each worker; -
accepted workers for the current/completed round; - failure reason if
the run failed.

Do not infer progress from elapsed time. Use actual backend state.

## Step 11.4: Render metric charts

Plot real persisted values by round. Handle missing rounds and partial
histories. Label axes and series. Make it clear that the metrics are
global test metrics, not local training accuracy.

## Step 11.5: Show baseline comparison

Display a concise comparison table or chart for final federated and
centralized metrics. Include the same metric definitions and test set
for both.

## Exit gate

The UI shows progress while training, updates every 2--3 seconds,
handles failures, and stops polling after a terminal state.

------------------------------------------------------------------------

# Phase 12 --- Finalize Docker Compose

## Step 12.1: Build production-like images

Use a Dockerfile for frontend and backend/worker as appropriate. Keep
worker image consistent across the three services and configure distinct
worker IDs and partition assignments.

## Step 12.2: Configure networking

-   Expose only frontend and backend ports needed by the host.
-   Keep database and workers on an internal Compose network unless host
    access is required for development.
-   Use service names for internal URLs.
-   Do not bake environment-specific URLs into source code.

## Step 12.3: Configure persistent volumes

Persist PostgreSQL data and artifacts. Verify that artifacts survive
container recreation.

## Step 12.4: Add health checks and startup resilience

Use health checks for database/backend/workers. Make backend startup
tolerate temporary worker unavailability and report it clearly. Do not
assume `depends_on` alone guarantees application readiness.

## Step 12.5: Verify clean startup

From a clean environment: 1. copy `.env.example` to `.env`; 2. build
images; 3. start services; 4. run migrations; 5. open the frontend; 6.
create and complete an experiment; 7. download artifacts; 8. stop and
start the stack again; 9. verify history and files remain available.

## Exit gate

A new developer can reproduce the complete workflow from the README.

------------------------------------------------------------------------

# Phase 13 --- Testing and fault injection

## Step 13.1: Unit tests

Complete the unit-test list in the specification, especially FedAvg,
partitioning, metrics, model schema validation, and state transitions.

## Step 13.2: Integration tests

Test API, DB, coordinator, worker protocol, and artifact storage
together. Keep tests small and deterministic.

## Step 13.3: Fault-injection tests

Create a controlled way to make one worker delay, fail, or return an
invalid update in a test environment. Do not expose unsafe
fault-injection controls in the normal user UI unless explicitly
intended.

Verify: - two valid workers meet quorum; - one valid worker does not; -
late responses are ignored; - a malformed update does not count; - a
worker from a prior round cannot contaminate the current round; - the
experiment receives a terminal status and a useful error reason.

## Step 13.4: Frontend tests

Test form validation, polling lifecycle, status rendering, chart empty
states, and export availability.

## Step 13.5: End-to-end test

Run the full acceptance scenario from the specification. Record the
commands and results in `docs/test-report.md`.

## Exit gate

All automated tests pass, and the failure path is demonstrated at least
once.

------------------------------------------------------------------------

# Phase 14 --- Documentation, polish, and release checklist

## Step 14.1: Complete README

Include: - project purpose; - architecture diagram; - prerequisites; -
environment setup; - startup/shutdown; - migration commands; - test
commands; - how to run an experiment; - how to download artifacts; -
troubleshooting; - reset procedure; - known limitations.

## Step 14.2: Document scientific assumptions

Document: - dataset source/loader and target mapping; - train/test
split; - preprocessing; - Non-IID partitioning algorithm; - local
training budget; - FedAvg equation and sample-count weighting; - metric
definitions and positive class; - centralized baseline procedure; -
seeds and limitations on reproducibility.

## Step 14.3: Inspect for misleading claims

Search documentation and UI for claims such as "guarantees privacy,"
"secure by design," or "production ready." Replace them with accurate
descriptions. State that raw training rows remain on worker containers
in the designed workflow, but model updates may still leak information.

## Step 14.4: Release checks

-   No hard-coded container IPs.
-   No committed secrets.
-   No fake metrics in normal UI.
-   No unbounded waits.
-   No duplicate round updates.
-   No test-set leakage.
-   No unsafe pickle transport.
-   No broken download links.
-   No undocumented manual setup.
-   No unhandled startup state after backend restart.

## Final exit gate

A reviewer can clone/open the repository, follow the README, run the
app, complete an experiment, inspect the real results, simulate a worker
failure, and download the model and report.

------------------------------------------------------------------------

# Suggested milestone order

  -----------------------------------------------------------------------
  Milestone               Deliverable             Must pass before
                                                  continuing
  ----------------------- ----------------------- -----------------------
  M1                      Repository skeleton and All services build and
                          healthy Compose         health checks pass
                          services                

  M2                      Dataset, preprocessing, Partitioning and
                          Non-IID partitioner     leakage tests pass

  M3                      MLP, local training,    CLI experiment and
                          FedAvg, baseline        algorithm tests pass

  M4                      Worker protocol and     Each worker can train
                          three containers        and return valid
                                                  updates

  M5                      Coordinator and quorum  3-worker success,
                                                  2-worker success,
                                                  1-worker failure

  M6                      Database, API,          API integration and
                          artifacts               export tests pass

  M7                      Frontend and polling    User can create,
                                                  monitor, and inspect
                                                  experiments

  M8                      Full Compose acceptance Fresh-start acceptance
                          and documentation       scenario passes
  -----------------------------------------------------------------------

## Recommended first instruction to the coding agent

> Read `FedLab_Software_Specification.md` and
> `FedLab_Implementation_Guide.md` completely. Inspect the existing
> repository before changing files. Do not implement the entire system
> in one pass. Begin with Phase 0 and Phase 1 only. Report the current
> repository state, the proposed file tree, the exact files you intend
> to create or modify, and the commands you will run. Then implement the
> skeleton, run the checks, and report evidence for each exit criterion.
> Wait for approval before starting Phase 2 if the user is supervising
> milestones; otherwise continue phase by phase, preserving the same
> gates and reporting after each phase.

## Уточнения для текущего проекта и повторной проверки (2026-11-18)

1. Сначала проверьте существующие `backend/app`, `worker/app`, `shared`,
   `frontend/src` и тесты. Компактная структура модулей допустима;
   переименовывать её под предложенное дерево не требуется.
2. Разделяйте подготовку публичного датасета и федеративные раунды.
   Backend готовит данные и имеет доступ ко всей выборке для baseline.
   Worker читает только свой том; запрос `/train` и ответ не содержат строк
   датасета. Это учебная изоляция обучения, а не приватность от backend.
3. Запускайте один процесс backend. Выполняйте подготовку данных, оценку
   и централизованное обучение вне цикла событий API. Проверьте доступность
   health/status во время обучения, а не только после завершения.
4. При перезапуске и ошибках координатора закрывайте незавершённые записи
   эксперимента, раунда и узлов согласованно. Не меняйте завершённую историю.
5. Выполните локальные проверки из корня в PowerShell:

   ```powershell
   python -m pytest backend/tests -q -p no:cacheprovider
   Push-Location backend
   python -m app.cli --rounds 2 --local-epochs 1
   Pop-Location
   Push-Location frontend
   npm ci
   npm run build
   Pop-Location
   docker compose --env-file .env.example config --quiet
   ```

6. Для контейнерной приёмки запустите Docker Desktop, проверьте
   `docker info`, затем следуйте запуску в README. Не перезаписывайте
   существующий `.env`. Подтвердите в отчёте три принятых узла в обычном
   запуске; остановите `worker-3` и повторите с двумя узлами; затем
   остановите `worker-2` и проверьте `QUORUM_NOT_REACHED` в новом запуске.
   Восстановите узлы командой `docker compose start worker-2 worker-3`.
7. Скачайте модель и отчёт, проверьте JSON и безопасную загрузку модели.
   Перезапустите backend во время отдельного запуска и проверьте состояния
   эксперимента, раунда и узлов; завершённые эксперименты должны сохраниться.
8. Сборка frontend не заменяет тесты формы, polling, ошибок и экспорта.
   До полной приёмки выполните сценарии раздела 15.3 спецификации.
   Если Docker недоступен, контейнерная приёмка остаётся непроверенной.
   CLI и подменённый HTTP transport не доказывают работу отдельных контейнеров.

Для автоматического повторения контейнерной части после `docker compose up
--build -d` выполните `python scripts/verify_compose.py` из корня. Сценарий
создаёт эксперименты, проверяет quorum, экспорт и перезапуск, сохраняет
`docs/compose-acceptance.json`, затем запускает остановленные сервисы.
Запускайте его при отсутствии чужих активных экспериментов: он временно
останавливает worker-2/worker-3 и принудительно завершает backend.
