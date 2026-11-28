"""Evaluate the six extended models using the baseline experiment protocol."""

import json
from pathlib import Path

import torch

from experiments import ALGORITHMS, SEEDS, run_evaluations


CHECKPOINT_ROOT = Path("checkpoints") / "extended_100k"
OUTPUT = Path("results") / "extended_100k" / "matches.csv"


def evaluate_extended(checkpoint_root: Path, output: Path) -> None:
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            directory = checkpoint_root / f"{algorithm}-seed{seed}"
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
            for name, value in (("algorithm", algorithm), ("seed", seed), ("steps", 100_000)):
                if config.get(name) != value or checkpoint.get(name) != value:
                    raise ValueError(f"{directory}: unexpected {name}")
            if not isinstance(config.get("epsilon_decay_steps"), int) or config["epsilon_decay_steps"] < 1:
                raise ValueError(f"{directory}: invalid epsilon_decay_steps")
    torch.set_num_threads(1)
    run_evaluations(checkpoint_root, output, exclusive=True)
    print(f"Saved evaluation results to {output}")


if __name__ == "__main__":
    evaluate_extended(CHECKPOINT_ROOT, OUTPUT)
