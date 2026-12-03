# REST API

FastAPI publishes OpenAPI at `/openapi.json` and Swagger UI at `/docs`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Backend liveness without secrets |
| `GET` | `/api/experiments` | Newest-first experiment list |
| `POST` | `/api/experiments` | Create a validated `CREATED` experiment |
| `GET` | `/api/experiments/{id}` | Configuration, state, and round summaries |
| `POST` | `/api/experiments/{id}/start` | Persist `QUEUED` and schedule work; returns `202` |
| `GET` | `/api/experiments/{id}/rounds` | Round history |
| `GET` | `/api/experiments/{id}/metrics` | Global test series and baseline metrics |
| `GET` | `/api/experiments/{id}/nodes` | Three partition sizes, class proportions, and latest statuses |
| `GET` | `/api/experiments/{id}/export/model` | Completed model JSON checkpoint |
| `GET` | `/api/experiments/{id}/export/report` | Completed report JSON |

Creation and start are separate. Start conflicts with non-created experiments and with another active run. Missing experiments/artifacts return `404`; invalid transitions and concurrent starts return `409`; Pydantic validation errors return `422`. Error details are safe for display and do not contain stack traces.

Create request example:

```json
{
  "name": "First run",
  "config": {
    "rounds": 3,
    "local_epochs": 2,
    "learning_rate": 0.05,
    "batch_size": 32,
    "seed": 42,
    "worker_timeout_seconds": 60
  }
}
```

All configuration bounds and defaults are in `shared/config.json` and enforced server-side.
