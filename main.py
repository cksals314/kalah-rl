"""Command-line entry point for training and evaluation."""

import argparse
import csv
from pathlib import Path

from evaluation.matches import create_agent, evaluate
from environment.mancala_env import OPPONENT_MIXES
from training.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Kalah reinforcement learning")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--algorithm", choices=("dqn", "double_dqn"), required=True)
    training.add_argument("--seed", type=int, default=1)
    training.add_argument("--steps", type=int, default=30_000)
    training.add_argument(
        "--epsilon-decay-steps", type=int, default=None,
        help="steps to decay epsilon to 0.05 (default: 80%% of training steps)",
    )
    training.add_argument("--opponent-mix", choices=tuple(OPPONENT_MIXES), default="standard")
    training.add_argument("--output", type=Path, required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--agent", choices=("random", "greedy", "minimax", "model"), required=True)
    evaluation.add_argument("--checkpoint")
    evaluation.add_argument("--opponent", choices=("random", "greedy", "minimax", "model"), required=True)
    evaluation.add_argument("--opponent-checkpoint")
    evaluation.add_argument("--agent-minimax-depth", type=int, choices=(2, 4, 6), default=4)
    evaluation.add_argument("--opponent-minimax-depth", type=int, choices=(2, 4, 6), default=4)
    evaluation.add_argument("--games", type=int, default=1)
    evaluation.add_argument("--seed", type=int, default=1)
    evaluation.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train(args.algorithm, args.seed, args.steps, args.output, args.epsilon_decay_steps, args.opponent_mix)
    else:
        agent = create_agent(args.agent, args.checkpoint, args.seed, minimax_depth=args.agent_minimax_depth)
        opponent = create_agent(
            args.opponent, args.opponent_checkpoint, args.seed + 1,
            minimax_depth=args.opponent_minimax_depth,
        )
        rows = evaluate(agent, opponent, args.games)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(row)


if __name__ == "__main__":
    main()
