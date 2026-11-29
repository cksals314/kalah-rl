"""Evaluate the 100k Double DQN Minimax-mixture experiment."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from environment.mancala_env import OPPONENT_MIXES
from evaluate_benchmark import MATCH_FIELDS, SUMMARY_FIELDS, run_matches, summarize_matches, write_csv
from evaluation.matches import create_agent


BASELINE = Path("results") / "model_comparison" / "summary.csv"
SEEDS = (1, 2, 3)


def evaluate_mix(
    checkpoint_root: Path, baseline_path: Path, output: Path, opponent_mix: str = "minimax2"
) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {output}")
    if opponent_mix not in ("minimax2", "minimax246"):
        raise ValueError(f"unsupported opponent mix: {opponent_mix}")

    models = []
    model_metadata = []
    for seed in SEEDS:
        directory = checkpoint_root / f"double_dqn-seed{seed}"
        path = directory / "model.pt"
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        expected = ("double_dqn", seed, 100_000)
        for item in (config, checkpoint):
            if (item.get("algorithm"), item.get("seed"), item.get("steps")) != expected:
                raise ValueError(f"{directory}: unexpected model metadata")
        if config.get("opponents") != OPPONENT_MIXES[opponent_mix] or config.get("epsilon_decay_steps") != 24_000:
            raise ValueError(f"{directory}: unexpected training conditions")
        models.append({"algorithm": "double_dqn", "seed": seed, "training_steps": 100_000,
                       "agent": create_agent("model", str(path))})
        model_metadata.append({"seed": seed, "checkpoint": str(path),
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    with baseline_path.open(newline="", encoding="utf-8") as file:
        baseline_rows = [row for row in csv.DictReader(file)
                         if row["algorithm"] == "double_dqn" and row["steps"] == "100000"]
    baseline = {row["opponent"]: row for row in baseline_rows}
    expected_opponents = {"random", "greedy", "minimax_depth2", "minimax_depth4", "minimax_depth6"}
    if len(baseline_rows) != 5 or set(baseline) != expected_opponents:
        raise ValueError(f"{baseline_path}: expected five 100k Double DQN baseline results")
    torch.set_num_threads(1)
    matches = run_matches(models)
    if len(matches) != 30:
        raise ValueError(f"expected 30 seat-level results, got {len(matches)}")
    summaries = summarize_matches(matches)
    if len(summaries) != 5:
        raise ValueError(f"expected five summaries, got {len(summaries)}")
    comparison = []
    for row in summaries:
        key = row["opponent"]
        if key == "minimax":
            key = f'minimax_depth{row["opponent_depth"]}'
        previous = baseline[key]
        old_win_rate = float(previous["mean_win_rate_pct"])
        new_win_rate = float(row["mean_win_rate"]) * 100
        comparison.append({
            "opponent": key, "games_per_seed": row["games_per_seed"],
            "baseline_win_rate_pct": old_win_rate,
            "baseline_ci95_margin_pct_points": float(previous["ci95_margin_pct_points"]),
            "mix_win_rate_pct": new_win_rate,
            "mix_ci95_margin_pct_points": float(row["ci95_half_width"]) * 100,
            "difference_pct_points": new_win_rate - old_win_rate,
        })

    output.mkdir(parents=True)
    write_csv(output / "matches.csv", matches, MATCH_FIELDS)
    write_csv(output / "summary.csv", summaries, SUMMARY_FIELDS)
    write_csv(output / "comparison.csv", comparison, list(comparison[0]))
    config = {
        "algorithm": "double_dqn",
        "training_steps": 100_000,
        "training_opponents": OPPONENT_MIXES[opponent_mix],
        "random_games_per_seat_per_seed": 100,
        "other_games_per_seat_per_seed": 1,
        "evaluation": "greedy model inference; two seats; three seeds",
        "confidence_interval": "95% Student-t interval across three seat-balanced seed win rates",
        "baseline": str(baseline_path),
        "baseline_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        "models": model_metadata,
    }
    (output / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved {len(matches)} seat-level results to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponent-mix", choices=("minimax2", "minimax246"), default="minimax2")
    parser.add_argument("--output", type=Path, help="New results directory (must not already exist)")
    args = parser.parse_args()
    output = args.output if args.output is not None else Path("results") / f"{args.opponent_mix}_mix"
    evaluate_mix(Path("checkpoints") / f"{args.opponent_mix}_mix", BASELINE,
                 output, args.opponent_mix)


if __name__ == "__main__":
    main()
