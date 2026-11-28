"""Baseline opponents for Kalah."""

import random
from typing import Protocol

from environment.mancala_game import MancalaGame


class Agent(Protocol):
    def select_action(self, game: MancalaGame) -> int: ...


class RandomAgent:
    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng if rng is not None else random.Random()

    def select_action(self, game: MancalaGame) -> int:
        return self.rng.choice(game.legal_actions())


class GreedyAgent:
    def select_action(self, game: MancalaGame) -> int:
        player = game.current_player
        store = 6 + 7 * player

        def value(action: int) -> tuple[int, int]:
            next_game = game.copy()
            result = next_game.move(action)
            return (int(result.extra_turn), next_game.board[store] - game.board[store])

        return max(game.legal_actions(), key=value)


class MinimaxAgent:
    def __init__(self, depth: int = 4) -> None:
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.depth = depth
        self.nodes_searched = 0

    def select_action(self, game: MancalaGame) -> int:
        player = game.current_player
        nodes = 1

        def search(state: MancalaGame, depth: int, alpha: float, beta: float) -> float:
            nonlocal nodes
            nodes += 1
            if depth == 0 or state.terminated:
                board = state.observation(player)
                score = board[6] - board[13]
                if state.terminated:
                    return float(score)
                return score + 0.1 * (sum(board[:6]) - sum(board[7:13]))

            maximizing = state.current_player == player
            best = float("-inf") if maximizing else float("inf")
            for action in state.legal_actions():
                child = state.copy()
                child.move(action)
                value = search(child, depth - 1, alpha, beta)
                if maximizing:
                    best = max(best, value)
                    alpha = max(alpha, best)
                else:
                    best = min(best, value)
                    beta = min(beta, best)
                if beta <= alpha:
                    break
            return best

        best_action = game.legal_actions()[0]
        best_value = float("-inf")
        alpha = float("-inf")
        for action in game.legal_actions():
            child = game.copy()
            child.move(action)
            value = search(child, self.depth - 1, alpha, float("inf"))
            if value > best_value:
                best_action, best_value = action, value
            alpha = max(alpha, best_value)
        self.nodes_searched = nodes
        return best_action
