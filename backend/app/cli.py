"""Run a small real federated experiment and centralized comparison locally."""

import argparse
import json

from .dataset import prepare_dataset
from .ml import create_model, evaluate, fedavg, train_centralized, train_local


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = prepare_dataset(args.seed)
    state = create_model(data.x_train.shape[1], args.seed).state_dict()
    history = []
    for round_number in range(1, args.rounds + 1):
        updates = []
        for partition in data.partitions:
            result = train_local(state, data.x_train[partition.indices], data.y_train[partition.indices],
                                 local_epochs=args.local_epochs, learning_rate=0.05,
                                 batch_size=32, seed=args.seed + round_number)
            updates.append((partition.worker_id, result.state, result.sample_count))
        state = fedavg(updates)
        history.append({"round": round_number, "metrics": evaluate(state, data.x_test, data.y_test)})
    baseline, _ = train_centralized(data.x_train, data.y_train,
                                    epochs=args.rounds * args.local_epochs, learning_rate=0.05,
                                    batch_size=32, seed=args.seed)
    print(json.dumps({"rounds": history, "centralized_baseline": evaluate(baseline, data.x_test, data.y_test)}, indent=2))


if __name__ == "__main__":
    main()
