"""Pure construction and validation of exported experiment payloads."""
import platform
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
import torch
from pydantic import BaseModel
from shared.protocol import encode_state
from .artifacts import ModelArtifact
from .ml import ARCHITECTURE_VERSION, HIDDEN_DIMS

class ExperimentReport(BaseModel):
    schema_version: str = "1.0"
    experiment: dict
    dataset: dict
    rounds: list[dict]
    final_federated_metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    baseline_training: dict
    errors: list[dict]
    artifact: dict


def build_model_payload(experiment_id, config, bundle, global_state, metadata) -> dict:
    model_payload = {
        "format_version": 1, "architecture": ARCHITECTURE_VERSION,
        "experiment_id": str(experiment_id), "seed": config["seed"],
        "package_versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "numpy": np.__version__, "scikit_learn": version("scikit-learn")},
        "input_dim": bundle.x_train.shape[1], "hidden_dims": list(HIDDEN_DIMS),
        "feature_names": list(bundle.feature_names), "target_mapping": metadata["target_mapping"],
        "preprocessing": {"type": "StandardScaler", "mean": bundle.scaler_mean.tolist(),
                          "scale": bundle.scaler_scale.tolist()},
        "state": {key: value.model_dump(mode="json") for key, value in encode_state(global_state).items()},
    }
    model_payload = ModelArtifact.model_validate(model_payload).model_dump(mode="json")
    return model_payload


def build_report(experiment_id, experiment_name, created_at, started_at, config, metadata, round_reports, final_metrics, baseline_metrics, errors) -> dict:
    report = {
        "schema_version": "1.0", "experiment": {"id": str(experiment_id), "name": experiment_name,
            "created_at": created_at, "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(), "config": config},
        "dataset": metadata, "rounds": round_reports,
        "final_federated_metrics": final_metrics, "baseline_metrics": baseline_metrics,
        "baseline_training": {"epochs": config["rounds"] * config["local_epochs"],
                              "learning_rate": config["learning_rate"],
                              "batch_size": config["batch_size"], "seed": config["seed"]},
        "errors": errors, "artifact": {"model_format_version": 1, "created_at": datetime.now(timezone.utc).isoformat()},
    }
    report = ExperimentReport.model_validate(report).model_dump(mode="json")
    return report


