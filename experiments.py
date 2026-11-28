"""Reproduce the planned evaluation and create figures from training logs."""

import csv
import json
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from evaluation.matches import create_agent, evaluate


ROOT = Path("checkpoints")
TABLES = Path("results") / "tables"
FIGURES = Path("results") / "figures"
ALGORITHMS = ("dqn", "double_dqn")
SEEDS = (1, 2, 3)


def model(algorithm: str, seed: int, root: Path | None = None):
    root = ROOT if root is None else root
    return create_agent("model", str(root / f"{algorithm}-seed{seed}" / "model.pt"))


def run_evaluations(
    checkpoint_root: Path | None = None, output_path: Path | None = None, *, exclusive: bool = False
) -> None:
    checkpoint_root = ROOT if checkpoint_root is None else checkpoint_root
    output_path = TABLES / "matches.csv" if output_path is None else output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["agent", "seed", "opponent", "opponent_seed", "seat", "games",
              "win_rate", "draw_rate", "loss_rate", "mean_score_difference"]
    with output_path.open("x" if exclusive else "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        def record(name, seed, agent, opponent_name, opponent_seed, opponent, games):
            for row in evaluate(agent, opponent, games):
                writer.writerow({"agent": name, "seed": seed, "opponent": opponent_name,
                                 "opponent_seed": opponent_seed, **row})
            file.flush()

        for first, second in (("random", "random"), ("greedy", "random"),
                              ("minimax", "random"), ("minimax", "greedy")):
            record(first, "", create_agent(first, seed=100), second, "",
                   create_agent(second, seed=101), 100 if "random" in (first, second) else 1)
        for algorithm in ALGORITHMS:
            for seed in SEEDS:
                agent = model(algorithm, seed, checkpoint_root)
                for opponent in ("random", "greedy", "minimax"):
                    record(algorithm, seed, agent, opponent, "",
                           create_agent(opponent, seed=1000 + seed),
                           100 if opponent == "random" else 1)
        for first_seed in SEEDS:
            for second_seed in SEEDS:
                record("dqn", first_seed, model("dqn", first_seed, checkpoint_root), "double_dqn", second_seed,
                       model("double_dqn", second_seed, checkpoint_root), 1)


def figures() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for metric, filename, ylabel in (
        ("episode_reward", "training.csv", "Episode reward (50-episode rolling mean)"),
        ("loss", "loss.csv", "Loss (500-update rolling mean)"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5))
        window = 50 if metric == "episode_reward" else 500
        for algorithm in ALGORITHMS:
            for seed in SEEDS:
                path = ROOT / f"{algorithm}-seed{seed}" / filename
                with path.open(newline="", encoding="utf-8") as file:
                    rows = list(csv.DictReader(file))
                points = [(int(row["step"]), float(row[metric])) for row in rows]
                xs, ys = [], []
                for i in range(window - 1, len(points), window):
                    xs.append(points[i][0])
                    ys.append(sum(value for _, value in points[i - window + 1:i + 1]) / window)
                ax.plot(xs, ys, label=f"{algorithm} seed {seed}", alpha=0.8)
        ax.set(xlabel="Transitions", ylabel=ylabel)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES / f"{metric}.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            path = ROOT / f"{algorithm}-seed{seed}" / "evaluation.csv"
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            steps = sorted({int(row["step"]) for row in rows if row["opponent"] == "random"})
            values = [sum(float(row["win_rate"]) for row in rows
                          if row["opponent"] == "random" and int(row["step"]) == step) / 2
                      for step in steps]
            ax.plot(steps, values, label=f"{algorithm} seed {seed}", marker="o")
    ax.set(xlabel="Transitions", ylabel="Seat-balanced win rate vs random", ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "evaluation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    torch.set_num_threads(1)
    configs = {}
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            directory = ROOT / f"{algorithm}-seed{seed}"
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            if config["steps"] != 30000 or config["algorithm"] != algorithm or config["seed"] != seed:
                raise ValueError(f"unexpected training configuration: {directory}")
            if not (directory / "model.pt").is_file():
                raise FileNotFoundError(directory / "model.pt")
            configs[f"{algorithm}-seed{seed}"] = config
    TABLES.mkdir(parents=True, exist_ok=True)
    logs = Path("results") / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            directory = ROOT / f"{algorithm}-seed{seed}"
            for name in ("training.csv", "evaluation.csv"):
                shutil.copyfile(directory / name, logs / f"{algorithm}-seed{seed}-{name}")
    metadata = {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "numpy", "matplotlib")},
        "evaluation": {
            "random_games_per_seat": 100,
            "deterministic_games_per_seat": 1,
            "baseline_seeds": [100, 101],
            "model_opponent_seed": "1000 + training seed",
            "minimax_depth": 4,
            "minimax_heuristic": "store difference + 0.1 * pit-stone difference",
        },
        "epsilon_schedule": "linear 1.0 to 0.05 over epsilon_decay_steps, then 0.05; "
                            "legacy runs without this field use 80% of steps",
        "runs": configs,
    }
    (TABLES / "experiment_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    run_evaluations()
    figures()


if __name__ == "__main__":
    main()
