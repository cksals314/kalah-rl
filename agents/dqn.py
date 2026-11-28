"""DQN network, target calculation, and inference."""

import random
from pathlib import Path

import torch
from torch import nn

from environment.mancala_game import MancalaGame


class QNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(14, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 6)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.layers(state)


def target_values(
    rewards: torch.Tensor,
    done: torch.Tensor,
    masks: torch.Tensor,
    online_values: torch.Tensor,
    target_values_: torch.Tensor,
    gamma: float,
    double: bool,
) -> torch.Tensor:
    if torch.any(~done & ~masks.any(dim=1)):
        raise ValueError("nonterminal transitions must have legal actions")
    safe_masks = masks.clone()
    safe_masks[done] = True
    target_masked = target_values_.masked_fill(~safe_masks, float("-inf"))
    if double:
        actions = online_values.masked_fill(~safe_masks, float("-inf")).argmax(dim=1)
        next_values = target_masked.gather(1, actions.unsqueeze(1)).squeeze(1)
    else:
        next_values = target_masked.max(dim=1).values
    return rewards + gamma * next_values.masked_fill(done, 0.0)


class DQNAgent:
    def __init__(self, network: QNetwork) -> None:
        self.network = network
        self.network.eval()

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "DQNAgent":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        network = QNetwork()
        network.load_state_dict(checkpoint["network"])
        return cls(network)

    def select_action(self, game: MancalaGame) -> int:
        legal = game.legal_actions()
        if not legal:
            raise ValueError("cannot select an action in a finished game")
        state = torch.tensor(game.observation(game.current_player), dtype=torch.float32) / 48
        with torch.no_grad():
            values = self.network(state)
            mask = torch.tensor([i in legal for i in range(6)], dtype=torch.bool)
            return int(values.masked_fill(~mask, float("-inf")).argmax().item())


def epsilon_action(
    network: QNetwork, state: list[float], mask: list[bool], epsilon: float, rng: random.Random
) -> int:
    legal = [i for i, valid in enumerate(mask) if valid]
    if not legal:
        raise ValueError("no legal actions")
    if rng.random() < epsilon:
        return rng.choice(legal)
    with torch.no_grad():
        values = network(torch.tensor(state, dtype=torch.float32))
        return int(values.masked_fill(~torch.tensor(mask), float("-inf")).argmax().item())
