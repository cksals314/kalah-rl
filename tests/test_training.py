import csv

import pytest

from agents.dqn import DQNAgent
from environment.mancala_game import MancalaGame
from training.train import train


@pytest.mark.parametrize("algorithm", ["dqn", "double_dqn"])
def test_training_updates_and_checkpoint_can_play(tmp_path, algorithm):
    train(algorithm, seed=7, steps=1000, output=tmp_path)
    with (tmp_path / "loss.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert rows[0]["step"] == "1000"
    agent = DQNAgent.from_checkpoint(tmp_path / "model.pt")
    game = MancalaGame()
    assert agent.select_action(game) in game.legal_actions()
