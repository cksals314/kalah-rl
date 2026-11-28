"""Compare Minimax depths against the six 100k models and baseline agents."""

import csv
import hashlib
import json
import platform
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from agents.baselines import Agent, GreedyAgent, MinimaxAgent
from environment.mancala_game import MancalaGame
from evaluation.matches import create_agent, play_match


DEPTHS = (2, 4, 6)
ALGORITHMS = ("dqn", "double_dqn")
SEEDS = (1, 2, 3)
PAIRS = ((2, 4), (2, 6), (4, 6))
CHECKPOINT_ROOT = Path("checkpoints") / "extended_100k"
OUTPUT = Path("results") / "minimax_depth"


class MeasuredMinimax:
    def __init__(self, depth: int) -> None:
        self.agent = MinimaxAgent(depth)
        self.decisions = 0
        self.total_ns = 0
        self.total_nodes = 0

    def select_action(self, game: MancalaGame) -> int:
        start = time.perf_counter_ns()
        action = self.agent.select_action(game)
        self.total_ns += time.perf_counter_ns() - start
        self.decisions += 1
        self.total_nodes += self.agent.nodes_searched
        return action

    @property
    def mean_ms(self) -> float | None:
        return self.total_ns / self.decisions / 1_000_000 if self.decisions else None


@dataclass
class Participant:
    name: str
    agent: Agent
    seed: int | None = None
    depth: int | None = None


@dataclass
class Match:
    experiment: str
    agent: str
    agent_seed: int | None
    agent_depth: int | None
    opponent: str
    opponent_depth: int | None
    agent_seat: int
    agent_score: int
    opponent_score: int
    score_difference: int
    result: str
    agent_minimax_decisions: int
    agent_minimax_mean_ms: float | None
    agent_minimax_total_nodes: int
    opponent_minimax_decisions: int
    opponent_minimax_mean_ms: float | None
    opponent_minimax_total_nodes: int


def minimax(depth: int) -> Participant:
    return Participant("minimax", MeasuredMinimax(depth), depth=depth)


def run_match(experiment: str, agent: Participant, opponent: Participant, seat: int) -> Match:
    first, second = (agent.agent, opponent.agent) if seat == 0 else (opponent.agent, agent.agent)
    first_score, second_score = play_match(first, second)
    score, opponent_score = (first_score, second_score) if seat == 0 else (second_score, first_score)
    difference = score - opponent_score
    agent_stats = agent.agent if isinstance(agent.agent, MeasuredMinimax) else None
    opponent_stats = opponent.agent if isinstance(opponent.agent, MeasuredMinimax) else None
    return Match(
        experiment, agent.name, agent.seed, agent.depth, opponent.name, opponent.depth, seat,
        score, opponent_score, difference, "win" if difference > 0 else "loss" if difference < 0 else "draw",
        agent_stats.decisions if agent_stats else 0,
        agent_stats.mean_ms if agent_stats else None,
        agent_stats.total_nodes if agent_stats else 0,
        opponent_stats.decisions if opponent_stats else 0,
        opponent_stats.mean_ms if opponent_stats else None,
        opponent_stats.total_nodes if opponent_stats else 0,
    )


def load_models(root: Path) -> tuple[dict[tuple[str, int], Agent], list[dict[str, object]]]:
    models: dict[tuple[str, int], Agent] = {}
    metadata: list[dict[str, object]] = []
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            path = root / f"{algorithm}-seed{seed}" / "model.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if (checkpoint.get("algorithm"), checkpoint.get("seed"), checkpoint.get("steps")) != (
                algorithm, seed, 100_000
            ):
                raise ValueError(f"{path}: unexpected model metadata")
            models[(algorithm, seed)] = create_agent("model", str(path))
            metadata.append({
                "algorithm": algorithm, "seed": seed, "steps": 100_000,
                "checkpoint": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    return models, metadata


def generate_matches(models: dict[tuple[str, int], Agent]) -> list[Match]:
    matches = []
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            for depth in DEPTHS:
                for seat in (0, 1):
                    agent = Participant(algorithm, models[(algorithm, seed)], seed=seed)
                    matches.append(run_match("rl_vs_minimax", agent, minimax(depth), seat))
    for first_depth, second_depth in PAIRS:
        for seat in (0, 1):
            matches.append(run_match("minimax_vs_minimax", minimax(first_depth), minimax(second_depth), seat))
    for depth in DEPTHS:
        for seat in (0, 1):
            matches.append(run_match(
                "minimax_vs_greedy", minimax(depth), Participant("greedy", GreedyAgent()), seat
            ))
    return matches


@dataclass
class Perspective:
    experiment: str
    depth: int
    opponent: str
    opponent_depth: int | None
    score_difference: int
    decisions: int
    mean_ms: float
    nodes: int


def summarize(matches: list[Match]) -> list[dict[str, object]]:
    groups: dict[tuple[str, int, str, int | None], list[Perspective]] = defaultdict(list)
    all_depths: dict[int, list[Perspective]] = defaultdict(list)
    for match in matches:
        perspectives = []
        if match.agent == "minimax":
            if match.agent_depth is None or match.agent_minimax_mean_ms is None:
                raise ValueError("missing agent Minimax measurements")
            perspectives.append(Perspective(
                match.experiment, match.agent_depth, match.opponent, match.opponent_depth,
                match.score_difference, match.agent_minimax_decisions,
                match.agent_minimax_mean_ms, match.agent_minimax_total_nodes,
            ))
        if match.opponent == "minimax":
            if match.opponent_depth is None or match.opponent_minimax_mean_ms is None:
                raise ValueError("missing opponent Minimax measurements")
            perspectives.append(Perspective(
                match.experiment, match.opponent_depth, match.agent, match.agent_depth,
                -match.score_difference, match.opponent_minimax_decisions,
                match.opponent_minimax_mean_ms, match.opponent_minimax_total_nodes,
            ))
        for perspective in perspectives:
            groups[(perspective.experiment, perspective.depth, perspective.opponent,
                    perspective.opponent_depth)].append(perspective)
            all_depths[perspective.depth].append(perspective)
    for depth, perspectives in all_depths.items():
        groups[("all", depth, "all", None)] = perspectives

    summaries = []
    for (experiment, depth, opponent, opponent_depth), values in sorted(
        groups.items(), key=lambda item: (item[0][0], item[0][1], item[0][2], item[0][3] or 0)
    ):
        games = len(values)
        wins = sum(value.score_difference > 0 for value in values)
        draws = sum(value.score_difference == 0 for value in values)
        losses = games - wins - draws
        decisions = sum(value.decisions for value in values)
        if decisions == 0:
            raise ValueError("Minimax group has no decisions")
        summaries.append({
            "experiment": experiment, "minimax_depth": depth, "opponent": opponent,
            "opponent_depth": opponent_depth, "games": games, "wins": wins, "draws": draws,
            "losses": losses, "win_rate": wins / games, "draw_rate": draws / games,
            "loss_rate": losses / games,
            "mean_score_difference": mean(value.score_difference for value in values),
            "minimax_decisions": decisions,
            "mean_minimax_decision_time_ms": sum(value.mean_ms * value.decisions for value in values) / decisions,
            "total_minimax_search_nodes": sum(value.nodes for value in values),
        })
    return summaries


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_results(summaries: list[dict[str, object]], directory: Path) -> None:
    def find(experiment: str, depth: int, opponent: str, opponent_depth: int | None = None) -> dict[str, object]:
        return next(row for row in summaries if (
            row["experiment"], row["minimax_depth"], row["opponent"], row["opponent_depth"]
        ) == (experiment, depth, opponent, opponent_depth))

    directory.mkdir()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for opponent, offset in (("dqn", -0.18), ("double_dqn", 0.18)):
        axes[0].bar([i + offset for i in range(3)],
                    [float(find("rl_vs_minimax", depth, opponent)["win_rate"]) * 100 for depth in DEPTHS],
                    width=0.36, label=f"vs {opponent}")
    axes[0].set(xticks=range(3), xticklabels=DEPTHS, xlabel="Minimax depth (plies)",
                ylabel="Minimax win rate (%)", ylim=(0, 100), title="Minimax vs RL")
    axes[0].legend()
    bottoms = [0.0] * len(PAIRS)
    for key, label in (("win_rate", "Win"), ("draw_rate", "Draw"), ("loss_rate", "Loss")):
        values = [float(find("minimax_vs_minimax", a, "minimax", b)[key]) * 100 for a, b in PAIRS]
        axes[1].bar(range(3), values, bottom=bottoms, label=label)
        bottoms = [a + b for a, b in zip(bottoms, values)]
    axes[1].set(xticks=range(3), xticklabels=[f"{a} vs {b}" for a, b in PAIRS],
                ylabel="First-named depth result (%)", ylim=(0, 100), title="Minimax depth matchups")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(directory / "win_rate_by_depth.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for opponent, offset in (("dqn", -0.25), ("double_dqn", 0), ("greedy", 0.25)):
        experiment = "minimax_vs_greedy" if opponent == "greedy" else "rl_vs_minimax"
        ax.bar([i + offset for i in range(3)],
               [float(find(experiment, depth, opponent)["mean_score_difference"]) for depth in DEPTHS],
               width=0.25, label=f"vs {opponent}")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set(xticks=range(3), xticklabels=DEPTHS, xlabel="Minimax depth (plies)",
           ylabel="Mean score difference (Minimax perspective)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "score_difference_by_depth.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(range(3), [float(find("all", depth, "all")["mean_minimax_decision_time_ms"]) for depth in DEPTHS])
    ax.set(xticks=range(3), xticklabels=DEPTHS, xlabel="Minimax depth (plies)",
           ylabel="Mean decision time (ms)", title="Decision-weighted mean across all matches")
    fig.tight_layout()
    fig.savefig(directory / "decision_time_by_depth.png", dpi=150)
    plt.close(fig)


def run_experiment(checkpoint_root: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {output}")
    torch.set_num_threads(1)
    models, model_metadata = load_models(checkpoint_root)
    started = datetime.now().astimezone().isoformat()
    output.mkdir()
    matches = generate_matches(models)
    if len(matches) != 48:
        raise ValueError(f"Expected 48 games, got {len(matches)}")
    summaries = summarize(matches)
    write_csv(output / "matches.csv", [asdict(match) for match in matches], [field.name for field in fields(Match)])
    write_csv(output / "summary.csv", summaries, list(summaries[0]))
    config = {
        "started_at": started, "finished_at": datetime.now().astimezone().isoformat(),
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in ("torch", "numpy", "matplotlib")},
        "models": model_metadata, "minimax_depths": list(DEPTHS),
        "depth_definition": "one ply per action, including extra turns",
        "evaluation_function": "terminal store difference; otherwise store difference + 0.1 * pit-stone difference",
        "rules": "two players, six pits each, four stones per pit; 48 stones, capture, extra turn and terminal sweep",
        "evaluation": {
            "rl_vs_minimax": "6 models x 3 depths x 2 seats = 36 games; greedy model inference, no exploration",
            "minimax_vs_minimax": "three depth pairs x 2 seats = 6 games",
            "minimax_vs_greedy": "3 depths x 2 seats = 6 games",
            "games_total": len(matches),
        },
        "timing": "perf_counter_ns around select_action; mean weighted by Minimax decision count",
        "node_count": "root plus each visited search position, including terminal and depth-cutoff leaves",
    }
    (output / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    plot_results(summaries, output / "figures")
    print(f"Saved {len(matches)} matches to {output}")


if __name__ == "__main__":
    run_experiment(CHECKPOINT_ROOT, OUTPUT)
