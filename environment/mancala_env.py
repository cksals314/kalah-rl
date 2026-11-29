"""Single-learner Gymnasium-style environment."""

import random
from typing import Any

from agents.baselines import Agent, GreedyAgent, MinimaxAgent, RandomAgent
from environment.mancala_game import MancalaGame


OPPONENT_MIXES = {
    "standard": {"random": 0.5, "greedy": 0.5},
    "minimax2": {"random": 0.2, "greedy": 0.2, "minimax_depth2": 0.6},
    "minimax246": {
        "random": 0.2, "greedy": 0.2,
        "minimax_depth2": 0.2, "minimax_depth4": 0.2, "minimax_depth6": 0.2,
    },
}


class MancalaEnv:
    def __init__(self, seed: int = 0, opponent_mix: str = "standard") -> None:
        if opponent_mix not in OPPONENT_MIXES:
            raise ValueError(f"unknown opponent mix: {opponent_mix}")
        self.rng = random.Random(seed)
        self.opponent_mix = opponent_mix
        self.episode = 0
        self.game = MancalaGame()
        self.player = 0
        self.opponent: Agent = RandomAgent(self.rng)

    def _observation(self) -> list[float]:
        return [stone / 48 for stone in self.game.observation(self.player)]

    def _info(self) -> dict[str, Any]:
        mask = [action in self.game.legal_actions() for action in range(6)]
        return {"action_mask": mask, "player": self.player}

    def _opponent_turns(self) -> None:
        while not self.game.terminated and self.game.current_player != self.player:
            self.game.move(self.opponent.select_action(self.game))

    def reset(self) -> tuple[list[float], dict[str, Any]]:
        self.game = MancalaGame()
        self.player = self.episode % 2
        self.episode += 1
        probabilities = OPPONENT_MIXES[self.opponent_mix]
        choice = self.rng.random()
        if choice < probabilities["random"]:
            self.opponent = RandomAgent(self.rng)
        elif choice < probabilities["random"] + probabilities["greedy"]:
            self.opponent = GreedyAgent()
        else:
            depth = 2
            if self.opponent_mix == "minimax246" and choice >= 0.6:
                depth = 4 if choice < 0.8 else 6
            self.opponent = MinimaxAgent(depth=depth)
        self._opponent_turns()
        return self._observation(), self._info()

    def step(self, action: int) -> tuple[list[float], float, bool, bool, dict[str, Any]]:
        if self.game.terminated:
            raise RuntimeError("reset the environment before stepping a finished game")
        self.game.move(action)
        self._opponent_turns()
        reward = 0.0
        if self.game.terminated:
            board = self.game.observation(self.player)
            reward = (board[6] - board[13]) / 48
        return self._observation(), reward, self.game.terminated, False, self._info()
