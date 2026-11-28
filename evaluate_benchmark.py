"""Run the final, unified Kalah evaluation across budgets, algorithms, and opponents."""

import csv
import json
from collections import defaultdict
from datetime import datetime
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

import torch

from evaluation.matches import create_agent, evaluate


CHECKPOINT_ROOT = Path("checkpoints")
OUTPUT = Path("results") / "benchmark"
ALGORITHMS = ("dqn", "double_dqn")
SEEDS = (1, 2, 3)
TRAINING_BUDGETS = (
    (30_000, Path(".")),
    (100_000, Path("extended_100k")),
)
MINIMAX_DEPTHS = (2, 4, 6)
RANDOM_GAMES_PER_SEAT = 100
DETERMINISTIC_GAMES_PER_SEAT = 1
T_CRITICAL_95 = {
    1: 12.706204736,
    2: 4.302652730,
    3: 3.182446305,
    4: 2.776445105,
    5: 2.570581836,
    6: 2.446911851,
    7: 2.364624252,
    8: 2.306004135,
    9: 2.262157163,
    10: 2.228138852,
}
MATCH_FIELDS = [
    "agent", "training_steps", "seed", "opponent", "opponent_depth", "seat", "games",
    "win_rate", "draw_rate", "loss_rate", "mean_score_difference",
]
SUMMARY_FIELDS = [
    "agent", "training_steps", "opponent", "opponent_depth", "seed_count",
    "games_per_seed", "mean_win_rate", "ci95_half_width", "mean_draw_rate",
    "mean_loss_rate", "mean_score_difference",
]


def load_models(checkpoint_root: Path):
    """Validate and load all 12 checkpoints before starting the evaluation."""
    models = []
    for steps, relative_root in TRAINING_BUDGETS:
        root = checkpoint_root / relative_root
        for algorithm in ALGORITHMS:
            for seed in SEEDS:
                directory = root / f"{algorithm}-seed{seed}"
                config_path = directory / "config.json"
                checkpoint_path = directory / "model.pt"
                if not config_path.is_file() or not checkpoint_path.is_file():
                    raise FileNotFoundError(f"Missing config or checkpoint: {directory}")

                config = json.loads(config_path.read_text(encoding="utf-8"))
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                expected = (algorithm, seed, steps)
                actual_config = (config.get("algorithm"), config.get("seed"), config.get("steps"))
                actual_checkpoint = (
                    checkpoint.get("algorithm"), checkpoint.get("seed"), checkpoint.get("steps")
                )
                if actual_config != expected or actual_checkpoint != expected:
                    raise ValueError(
                        f"{directory}: expected metadata {expected}, "
                        f"got config={actual_config}, checkpoint={actual_checkpoint}"
                    )
                if steps == 100_000 and config.get("epsilon_decay_steps") != 24_000:
                    raise ValueError(
                        f"{directory}: 100k runs must use epsilon_decay_steps=24000"
                    )
                models.append({
                    "algorithm": algorithm,
                    "seed": seed,
                    "training_steps": steps,
                    "agent": create_agent("model", str(checkpoint_path)),
                })
    return models


def run_matches(models) -> list[dict[str, object]]:
    """Evaluate every model against Random, Greedy, and three Minimax depths."""
    matches = []
    for model in models:
        opponents = [
            ("random", None, RANDOM_GAMES_PER_SEAT),
            ("greedy", None, DETERMINISTIC_GAMES_PER_SEAT),
            *[("minimax", depth, DETERMINISTIC_GAMES_PER_SEAT) for depth in MINIMAX_DEPTHS],
        ]
        for opponent_name, depth, games in opponents:
            opponent = create_agent(
                opponent_name,
                seed=1000 + model["seed"],
                minimax_depth=4 if depth is None else depth,
            )
            for result in evaluate(model["agent"], opponent, games):
                matches.append({
                    "agent": model["algorithm"],
                    "training_steps": model["training_steps"],
                    "seed": model["seed"],
                    "opponent": opponent_name,
                    "opponent_depth": depth,
                    **result,
                })
    return matches


def summarize_matches(matches: list[dict[str, object]]) -> list[dict[str, object]]:
    """Compute seed-balanced means and two-sided 95% Student-t intervals."""
    per_seed = defaultdict(list)
    for row in matches:
        key = (
            row["agent"], row["training_steps"], row["opponent"],
            row["opponent_depth"], row["seed"],
        )
        per_seed[key].append(row)

    grouped = defaultdict(list)
    for key, seat_rows in per_seed.items():
        if len(seat_rows) != 2 or {int(row["seat"]) for row in seat_rows} != {0, 1}:
            raise ValueError(f"Expected one evaluation row per seat for {key}")
        grouped[key[:4]].append({
            "win_rate": mean(float(row["win_rate"]) for row in seat_rows),
            "draw_rate": mean(float(row["draw_rate"]) for row in seat_rows),
            "loss_rate": mean(float(row["loss_rate"]) for row in seat_rows),
            "mean_score_difference": mean(
                float(row["mean_score_difference"]) for row in seat_rows
            ),
            "games": sum(int(row["games"]) for row in seat_rows),
        })

    summaries = []
    for key, seed_metrics in sorted(
        grouped.items(),
        key=lambda item: (
            item[0][1], item[0][0], item[0][2],
            -1 if item[0][3] is None else item[0][3],
        ),
    ):
        seed_count = len(seed_metrics)
        if seed_count < 2:
            raise ValueError(f"At least two seeds are required for a confidence interval: {key}")
        win_rates = [item["win_rate"] for item in seed_metrics]
        t_critical = T_CRITICAL_95.get(seed_count - 1)
        if t_critical is None:
            raise ValueError(f"No 95% t critical value configured for n={seed_count}")
        ci_half_width = t_critical * stdev(win_rates) / sqrt(seed_count)
        summaries.append({
            "agent": key[0],
            "training_steps": key[1],
            "opponent": key[2],
            "opponent_depth": key[3],
            "seed_count": seed_count,
            "games_per_seed": int(mean(item["games"] for item in seed_metrics)),
            "mean_win_rate": mean(win_rates),
            "ci95_half_width": ci_half_width,
            "mean_draw_rate": mean(item["draw_rate"] for item in seed_metrics),
            "mean_loss_rate": mean(item["loss_rate"] for item in seed_metrics),
            "mean_score_difference": mean(
                item["mean_score_difference"] for item in seed_metrics
            ),
        })
    return summaries


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(checkpoint_root: Path = CHECKPOINT_ROOT, output: Path = OUTPUT) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing benchmark results: {output}")

    torch.set_num_threads(1)
    models = load_models(checkpoint_root)
    matches = run_matches(models)
    expected_matches = len(ALGORITHMS) * len(SEEDS) * len(TRAINING_BUDGETS) * 5 * 2
    if len(matches) != expected_matches:
        raise ValueError(f"Expected {expected_matches} seat-level rows, got {len(matches)}")
    summaries = summarize_matches(matches)

    output.mkdir(parents=True)
    write_csv(output / "matches.csv", matches, MATCH_FIELDS)
    write_csv(output / "summary.csv", summaries, SUMMARY_FIELDS)
    config = {
        "created_at": datetime.now().astimezone().isoformat(),
        "training_budgets": [steps for steps, _ in TRAINING_BUDGETS],
        "algorithms": list(ALGORITHMS),
        "seeds": list(SEEDS),
        "opponents": ["random", "greedy", "minimax"],
        "minimax_depths": list(MINIMAX_DEPTHS),
        "random_games_per_seat": RANDOM_GAMES_PER_SEAT,
        "deterministic_games_per_seat": DETERMINISTIC_GAMES_PER_SEAT,
        "inference": "greedy policy; no epsilon exploration",
        "aggregation": "average the two seat-specific rates per seed, then average across seeds",
        "confidence_interval": (
            "95% Student t interval over three seed-level seat-balanced win rates; "
            "unclipped to [0, 1]"
        ),
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(matches)} seat-level results and {len(summaries)} summaries to {output}")


if __name__ == "__main__":
    run_benchmark()
