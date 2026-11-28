"""Single-learner Gymnasium-style environment."""

import random
from typing import Any

from agents.baselines import Agent, GreedyAgent, RandomAgent
from environment.mancala_game import MancalaGame


class MancalaEnv:
    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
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
        self.opponent = RandomAgent(self.rng) if self.rng.random() < 0.5 else GreedyAgent()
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
