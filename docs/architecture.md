# FedLab architecture and ML assumptions

## Services and data flow

```mermaid
flowchart LR
  Browser[React + TypeScript UI] -->|REST polling / create / start| API[FastAPI coordinator]
  API --> DB[(PostgreSQL 18)]
  API -->|one private training volume per worker| W1[worker-1 container]
  API -->|one private training volume per worker| W2[worker-2 container]
  API -->|one private training volume per worker| W3[worker-3 container]
  W1 -->|JSON tensor update + count| API
  W2 -->|JSON tensor update + count| API
  W3 -->|JSON tensor update + count| API
  API -->|global evaluation only| TestSet[Held-out test split]
  API --> Artifacts[(Persistent model and report volume)]
```

The backend creates a deterministic split, fits preprocessing on training data only, and stores only each worker's assigned training partition in its own volume. A worker container mounts only its own volume read-only. The held-out test rows remain in coordinator memory and are never written to worker volumes or sent in worker requests. Workers train in independent Python processes and return bounded JSON tensor values, diagnostic loss, duration, and sample count.

The backend persists experiments, rounds, worker runs, and baseline metrics in PostgreSQL. It uses Alembic migrations at startup. A single asynchronous experiment task is supported. Round requests run concurrently with a configured deadline; valid updates from two workers are sufficient. Late, malformed, stale, or duplicate responses do not enter FedAvg. On backend restart, persisted queued/running jobs are marked failed as interrupted.

## Dataset and preprocessing

- Loader: `sklearn.datasets.load_breast_cancer` (Wisconsin Diagnostic dataset).
- Target convention: benign is class `0`; malignant is class `1` and the positive class.
- Split: deterministic stratified 80/20 train/test split using the experiment seed (default `42`).
- Preprocessing: `StandardScaler` fit only on the training split and applied unchanged to test and worker data. Feature order follows scikit-learn's loader.
- Worker partitioning: for sorted labels `0` and `1`, shuffle row indices with a seeded NumPy generator and allocate class-specific slices in the configured proportions `[0.66, 0.24, 0.10]` and `[0.10, 0.30, 0.60]`. This creates intentional label skew. The implementation fails when any worker would receive fewer than ten examples of a class; it never silently switches to IID.

## Model, training, and metrics

All workers, global initialization, and centralized baseline use the canonical `mlp-binary-v1` model: input feature count → 32 ReLU → 16 ReLU → one logit. Workers use `BCEWithLogitsLoss`, SGD, configured local epochs, learning rate, batch size, and a deterministic round seed. Each round starts by loading the current global state.

For accepted workers `S`, FedAvg computes each floating-point tensor as `sum(n_k * w_k) / sum(n_k)` over accepted sample counts only. At least two distinct valid workers are required. Input keys, shapes, dtypes, finiteness, and counts are validated.

Metrics are global held-out test loss, accuracy, precision, recall, and F1. Precision/recall/F1 use malignant class `1` and `zero_division=0`. The centralized baseline trains the same model over the union of training partitions for `rounds * local_epochs` epochs and uses the same preprocessor and test set.

## Security and limitations

The HTTP tensor protocol uses explicit key/shape/dtype/value arrays, finite-number checks, tensor-count and value-count bounds, and an 8 MB request limit. It never uses pickle. Artifact filenames are generated from experiment UUIDs and resolved under the configured artifact root. Services are intended for loopback access only. There is no authentication, secure aggregation, differential privacy, or production hardening. Model updates themselves may reveal information even though raw examples are not sent to the coordinator.
