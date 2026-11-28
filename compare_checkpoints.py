"""Compare existing 30k model weights with the extended run at 30k."""

import json
from pathlib import Path

import torch

from experiments import ALGORITHMS, SEEDS


BASELINE_ROOT = Path("checkpoints")
EXTENDED_ROOT = BASELINE_ROOT / "extended_100k"
BASELINE_CONFIG = Path("results") / "tables" / "experiment_config.json"
SHARED_SETTINGS = (
    "algorithm", "seed", "learning_rate", "gamma", "batch_size", "learning_starts",
    "replay_capacity", "target_update_interval", "opponents", "device", "torch_version",
)


def compare_runs(baseline_root: Path, extended_root: Path, baseline_config: Path) -> bool:
    recorded = json.loads(baseline_config.read_text(encoding="utf-8"))["runs"]
    all_equal = True
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            name = f"{algorithm}-seed{seed}"
            config = json.loads((extended_root / name / "config.json").read_text(encoding="utf-8"))
            previous = recorded[name]
            if previous["steps"] != 30_000 or config.get("steps") != 100_000:
                raise ValueError(f"{name}: expected 30,000 and 100,000 transition runs")
            if config.get("epsilon_decay_steps") != 24_000:
                raise ValueError(f"{name}: epsilon_decay_steps must be 24,000 for this comparison")
            for setting in SHARED_SETTINGS:
                if setting not in previous or setting not in config or previous[setting] != config[setting]:
                    raise ValueError(f"{name}: differing or missing setting {setting}")
            old = torch.load(baseline_root / name / "model.pt", map_location="cpu", weights_only=True)
            new = torch.load(extended_root / name / "model-30000.pt", map_location="cpu", weights_only=True)
            for checkpoint in (old, new):
                if (checkpoint.get("algorithm"), checkpoint.get("seed"), checkpoint.get("steps")) != (
                    algorithm, seed, 30_000
                ):
                    raise ValueError(f"{name}: unexpected checkpoint metadata")
            old_weights, new_weights = old["network"], new["network"]
            matching_keys = old_weights.keys() == new_weights.keys()
            different = [
                key for key in old_weights.keys() & new_weights.keys()
                if old_weights[key].dtype != new_weights[key].dtype
                or not torch.equal(old_weights[key], new_weights[key])
            ]
            equal = matching_keys and not different
            all_equal = all_equal and equal
            print(f"{name}: {'identical' if equal else 'different'}")
            if not matching_keys:
                print(f"  differing keys: {sorted(old_weights.keys() ^ new_weights.keys())}")
            if different:
                print(f"  differing tensors: {', '.join(sorted(different))}")
    return all_equal


if __name__ == "__main__":
    if not compare_runs(BASELINE_ROOT, EXTENDED_ROOT, BASELINE_CONFIG):
        raise SystemExit(1)
