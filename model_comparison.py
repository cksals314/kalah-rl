"""Evaluate missing 30k Minimax matches and summarize all model win rates."""

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import torch

from evaluation.matches import create_agent, play_match
from experiments import ALGORITHMS, SEEDS


OPPONENTS = ("random", "greedy", "minimax_depth2", "minimax_depth4", "minimax_depth6")
T_95_DF2 = 4.302652729911275
OUTPUT = Path("results") / "model_comparison"


@dataclass(frozen=True)
class SeatResult:
    steps: int
    algorithm: str
    seed: int
    opponent: str
    seat: int
    games: int
    win_rate: float


@dataclass(frozen=True)
class Summary:
    opponent: str
    steps: int
    algorithm: str
    games: int
    seeds: int
    seed1_win_rate_pct: float
    seed2_win_rate_pct: float
    seed3_win_rate_pct: float
    mean_win_rate_pct: float
    ci95_margin_pct_points: float


def read_baselines(path: Path, steps: int) -> list[SeatResult]:
    records = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["agent"] not in ALGORITHMS or row["opponent"] not in ("random", "greedy", "minimax"):
                continue
            opponent = "minimax_depth4" if row["opponent"] == "minimax" else row["opponent"]
            records.append(SeatResult(steps, row["agent"], int(row["seed"]), opponent,
                                      int(row["seat"]), int(row["games"]), float(row["win_rate"])))
    return records


def read_100k_depths(path: Path) -> list[SeatResult]:
    records = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["experiment"] != "rl_vs_minimax":
                continue
            if row["result"] not in ("win", "draw", "loss"):
                raise ValueError(f"invalid match result in {path}: {row['result']}")
            records.append(SeatResult(
                100_000, row["agent"], int(row["agent_seed"]),
                f"minimax_depth{int(row['opponent_depth'])}", int(row["agent_seat"]),
                1, float(row["result"] == "win"),
            ))
    return records


def validate_models(root: Path, depth_config: Path) -> list[dict[str, object]]:
    config = json.loads(depth_config.read_text(encoding="utf-8"))
    prior_hashes = {(model["algorithm"], model["seed"]): model["sha256"] for model in config["models"]}
    metadata = []
    for steps in (30_000, 100_000):
        base = root if steps == 30_000 else root / "extended_100k"
        for algorithm in ALGORITHMS:
            for seed in SEEDS:
                path = base / f"{algorithm}-seed{seed}" / "model.pt"
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                if (checkpoint.get("algorithm"), checkpoint.get("seed"), checkpoint.get("steps")) != (
                    algorithm, seed, steps
                ):
                    raise ValueError(f"{path}: unexpected model metadata")
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if steps == 100_000 and prior_hashes.get((algorithm, seed)) != digest:
                    raise ValueError(f"{path}: model differs from the earlier Minimax depth experiment")
                metadata.append({"algorithm": algorithm, "seed": seed, "steps": steps,
                                 "checkpoint": str(path), "sha256": digest})
    return metadata


def evaluate_missing(root: Path) -> tuple[list[SeatResult], list[dict[str, object]]]:
    records = []
    matches = []
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            model = create_agent("model", str(root / f"{algorithm}-seed{seed}" / "model.pt"))
            for depth in (2, 6):
                for seat in (0, 1):
                    opponent = create_agent("minimax", minimax_depth=depth)
                    first, second = (model, opponent) if seat == 0 else (opponent, model)
                    first_score, second_score = play_match(first, second)
                    score, other_score = (first_score, second_score) if seat == 0 else (second_score, first_score)
                    result = "win" if score > other_score else "loss" if score < other_score else "draw"
                    records.append(SeatResult(30_000, algorithm, seed, f"minimax_depth{depth}",
                                              seat, 1, float(result == "win")))
                    matches.append({"algorithm": algorithm, "seed": seed, "depth": depth,
                                    "seat": seat, "model_score": score, "opponent_score": other_score,
                                    "result": result})
    return records, matches


def summarize(records: list[SeatResult]) -> list[Summary]:
    indexed = {}
    for row in records:
        key = (row.steps, row.algorithm, row.opponent, row.seed, row.seat)
        if key in indexed:
            raise ValueError(f"duplicate result: {key}")
        if row.games < 1 or not 0 <= row.win_rate <= 1:
            raise ValueError(f"invalid result: {row}")
        indexed[key] = row
    expected = {(steps, algorithm, opponent, seed, seat)
                for steps in (30_000, 100_000) for algorithm in ALGORITHMS
                for opponent in OPPONENTS for seed in SEEDS for seat in (0, 1)}
    if set(indexed) != expected:
        raise ValueError(f"incomplete or unexpected results: missing={expected - set(indexed)}, "
                         f"extra={set(indexed) - expected}")

    summaries = []
    for opponent in OPPONENTS:
        for steps in (30_000, 100_000):
            for algorithm in ALGORITHMS:
                rates = []
                total_games = 0
                games_per_seat = 100 if opponent == "random" else 1
                for seed in SEEDS:
                    seats = [indexed[(steps, algorithm, opponent, seed, seat)] for seat in (0, 1)]
                    if any(row.games != games_per_seat for row in seats):
                        raise ValueError(f"unexpected game count: {seats}")
                    rates.append(mean(row.win_rate for row in seats) * 100)
                    total_games += sum(row.games for row in seats)
                margin = T_95_DF2 * stdev(rates) / math.sqrt(len(rates))
                summaries.append(Summary(
                    opponent, steps, algorithm, total_games, len(rates),
                    rates[0], rates[1], rates[2], mean(rates), margin,
                ))
    return summaries


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path = OUTPUT) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {output}")
    baseline_paths = [Path("results") / "tables" / "matches.csv",
                      Path("results") / "extended_100k" / "matches.csv"]
    depth_path = Path("results") / "minimax_depth" / "matches.csv"
    depth_config = depth_path.parent / "experiment_config.json"
    models = validate_models(Path("checkpoints"), depth_config)
    baselines = read_baselines(baseline_paths[0], 30_000) + read_baselines(baseline_paths[1], 100_000)
    depth_records = read_100k_depths(depth_path)
    baseline_depth4 = {row for row in baselines
                       if row.steps == 100_000 and row.opponent == "minimax_depth4"}
    depth4 = [row for row in depth_records if row.opponent == "minimax_depth4"]
    if len(depth4) != 12 or set(depth4) != baseline_depth4:
        raise ValueError("100k depth-4 results disagree with the original evaluation")
    torch.set_num_threads(1)
    new_records, matches = evaluate_missing(Path("checkpoints"))
    summaries = summarize(baselines + [row for row in depth_records if row.opponent != "minimax_depth4"]
                          + new_records)
    table = []
    for opponent in OPPONENTS:
        row: dict[str, object] = {"opponent": opponent, "games_per_model": 600 if opponent == "random" else 6}
        for summary in summaries:
            if summary.opponent == opponent:
                key = f"{summary.algorithm}_{summary.steps // 1000}k"
                row[key] = f"{summary.mean_win_rate_pct:.1f} \u00b1 {summary.ci95_margin_pct_points:.1f}"
        table.append(row)
    output.mkdir()
    write_csv(output / "new_30k_matches.csv", matches)
    write_csv(output / "summary.csv", [asdict(summary) for summary in summaries])
    write_csv(output / "win_rate_table.csv", table)
    sources = baseline_paths + [depth_path, depth_config]
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "new_evaluation": "30k models vs Minimax depths 2 and 6; 3 seeds, both seats, 1 game per seat",
        "model_inference": "greedy, without exploration",
        "confidence_interval": "mean seed win rate +/- t(0.975, df=2) * sample standard deviation / sqrt(3)",
        "confidence_interval_warning": "Only 3 seeds; normality is unverified and zero variation gives zero margin.",
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "models": models,
    }
    (output / "experiment_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(matches)} new matches and {len(summaries)} summaries to {output}")


if __name__ == "__main__":
    run()
