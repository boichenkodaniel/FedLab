"""Run acceptance against the local Compose stack; restore workers afterwards."""

import json
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8000/api"
POLL_LATENCIES = []


def api(path, body=None):
    request = Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def docker(*args):
    subprocess.run(["docker", "compose", *args], cwd=ROOT, check=True)


def wait_health():
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            if api("/health")["status"] == "ok":
                return
        except Exception:
            pass
        time.sleep(1)
    raise AssertionError("Backend did not become healthy")


def create(name, **config):
    experiment = api("/experiments", {"name": "Acceptance: " + name,
                     "config": {"rounds": 2, "local_epochs": 1,
                                "worker_timeout_seconds": 5, **config}})
    experiment_id = experiment["id"]
    api(f"/experiments/{experiment_id}/start", {})
    return experiment_id


def wait_terminal(experiment_id):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        started = time.monotonic()
        detail = api(f"/experiments/{experiment_id}")
        assert api("/health")["status"] == "ok"
        POLL_LATENCIES.append(time.monotonic() - started)
        if detail["status"] in ("FAILED", "COMPLETED"):
            return detail
        time.sleep(0.3)
    raise AssertionError("Experiment did not finish")


def verify_three_workers(results):
    docker("start", "worker-1", "worker-2", "worker-3")
    time.sleep(3)
    normal_id = create("three workers")
    normal = wait_terminal(normal_id)
    assert normal["status"] == "COMPLETED", normal
    assert len(normal["rounds"]) == 2
    assert all(len(r["accepted_worker_ids"]) == 3 for r in normal["rounds"])
    report = api(f"/experiments/{normal_id}/export/report")
    model = api(f"/experiments/{normal_id}/export/model")
    assert report["baseline_metrics"] and report["final_federated_metrics"]
    assert model["experiment_id"] == normal_id
    docker("exec", "-T", "backend", "python", "-c",
           "import sys; from pathlib import Path; "
           "from app.artifacts import load_model_artifact; "
           "load_model_artifact(Path('/app/artifacts') / sys.argv[1] / 'model.json')",
           normal_id)
    results["three_workers"] = {"id": normal_id, "status": normal["status"],
                                "rounds": len(normal["rounds"]), "exports_validated": True}
    print("PASS: three workers, two rounds, report and safe model load", flush=True)

    return normal_id


def verify_two_workers(results):
    docker("stop", "worker-3")
    pair_id = create("two workers")
    pair = wait_terminal(pair_id)
    assert pair["status"] == "COMPLETED", pair
    assert all(set(r["accepted_worker_ids"]) == {"worker-1", "worker-2"} for r in pair["rounds"])
    results["two_workers"] = {"id": pair_id, "status": pair["status"]}
    print("PASS: two-worker quorum", flush=True)



def verify_one_worker(results):
    docker("stop", "worker-2")
    single_id = create("one worker")
    single = wait_terminal(single_id)
    assert single["status"] == "FAILED", single
    assert single["rounds"][0]["error_code"] == "QUORUM_NOT_REACHED"
    results["one_worker"] = {"id": single_id, "status": single["status"],
                             "error_code": single["rounds"][0]["error_code"]}
    print("PASS: one worker fails quorum", flush=True)



def verify_restart(results, normal_id):
    # With two workers stopped, the active round waits for its deadline.
    interrupted_id = create("backend interruption", rounds=50, local_epochs=20,
                            worker_timeout_seconds=60)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        detail = api(f"/experiments/{interrupted_id}")
        if detail["status"] == "RUNNING" and detail["rounds"]:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("No active round to interrupt")
    docker("kill", "backend")
    docker("up", "-d", "--no-deps", "backend")
    wait_health()
    interrupted = api(f"/experiments/{interrupted_id}")
    assert interrupted["status"] == "FAILED", interrupted
    assert interrupted["rounds"][-1]["error_code"] == "BACKEND_RESTARTED"
    nodes = api(f"/experiments/{interrupted_id}/nodes")
    assert all(n["status"] != "TRAINING" for n in nodes)
    assert api(f"/experiments/{normal_id}")["status"] == "COMPLETED"
    assert api(f"/experiments/{normal_id}/export/report")["experiment"]["id"] == normal_id
    results["restart"] = {"id": interrupted_id, "status": interrupted["status"],
                          "round_error": "BACKEND_RESTARTED", "history_preserved": True}
    print("PASS: restart reconciliation and completed history", flush=True)


def main():
    results = {"checked_at": datetime.now(timezone.utc).isoformat()}
    wait_health()
    with urlopen("http://127.0.0.1:5173", timeout=10) as response:
        assert response.status == 200
        results["frontend_http"] = response.status
    try:
        normal_id = verify_three_workers(results)
        verify_two_workers(results)
        verify_one_worker(results)
        verify_restart(results, normal_id)
    finally:
        docker("start", "worker-1", "worker-2", "worker-3", "backend")
        results["max_detail_and_health_poll_seconds"] = max(POLL_LATENCIES, default=0)
        (ROOT / "docs" / "compose-acceptance.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
