"""Run matches using the same game engine as training."""

import random

from agents.baselines import Agent, GreedyAgent, MinimaxAgent, RandomAgent
from agents.dqn import DQNAgent
from environment.mancala_game import MancalaGame


def create_agent(
    name: str, checkpoint: str | None = None, seed: int = 0, minimax_depth: int = 4
) -> Agent:
    if name == "random":
        return RandomAgent(random.Random(seed))
    if name == "greedy":
        return GreedyAgent()
    if name == "minimax":
        return MinimaxAgent(depth=minimax_depth)
    if name == "model":
        if not checkpoint:
            raise ValueError("model requires a checkpoint")
        return DQNAgent.from_checkpoint(checkpoint)
    raise ValueError(f"unknown agent: {name}")


def play_match(first: Agent, second: Agent) -> tuple[int, int]:
    game = MancalaGame()
    agents = (first, second)
    while not game.terminated:
        game.move(agents[game.current_player].select_action(game))
    return game.board[6], game.board[13]


def evaluate(agent: Agent, opponent: Agent, games: int) -> list[dict[str, float | int]]:
    if games < 1:
        raise ValueError("games must be positive")
    results = []
    for seat in (0, 1):
        scores = []
        for _ in range(games):
            first, second = (agent, opponent) if seat == 0 else (opponent, agent)
            a, b = play_match(first, second)
            scores.append(a - b if seat == 0 else b - a)
        results.append({
            "seat": seat,
            "games": games,
            "win_rate": sum(score > 0 for score in scores) / games,
            "draw_rate": sum(score == 0 for score in scores) / games,
            "loss_rate": sum(score < 0 for score in scores) / games,
            "mean_score_difference": sum(scores) / games,
        })
    return results
