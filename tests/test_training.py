import csv
import json
import sys

import pytest

import main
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
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert config["epsilon_decay_steps"] == 800


@pytest.mark.parametrize(("decay", "expected"), [
    (None, [0.7625, 0.525, 0.2875, 0.05, 0.05]),
    (2, [0.525, 0.05, 0.05, 0.05, 0.05]),
])
def test_training_epsilon_decay(tmp_path, monkeypatch, decay, expected):
    observed = []

    def choose_action(network, state, mask, epsilon, rng):
        observed.append(epsilon)
        return next(i for i, valid in enumerate(mask) if valid)

    monkeypatch.setattr("training.train.epsilon_action", choose_action)
    monkeypatch.setattr("training.train.evaluate", lambda *args: [])
    train("dqn", seed=1, steps=5, output=tmp_path, epsilon_decay_steps=decay)
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert observed == pytest.approx(expected)
    assert config["epsilon_decay_steps"] == (4 if decay is None else decay)


@pytest.mark.parametrize("decay", [0, -1])
def test_invalid_decay_fails_before_writing(tmp_path, decay):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="epsilon_decay_steps must be positive"):
        train("dqn", seed=1, steps=5, output=output, epsilon_decay_steps=decay)
    assert not output.exists()


def test_cli_passes_epsilon_decay(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(main, "train", lambda *args: calls.append(args))
    monkeypatch.setattr(sys, "argv", [
        "main.py", "train", "--algorithm", "dqn", "--seed", "2", "--steps", "100000",
        "--epsilon-decay-steps", "24000", "--output", str(tmp_path),
    ])
    main.main()
    assert calls == [("dqn", 2, 100000, tmp_path, 24000, "standard")]


def test_training_minimax_mix_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr("training.train.evaluate", lambda *args: [])
    train("double_dqn", seed=1, steps=5, output=tmp_path, opponent_mix="minimax2")
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert config["opponents"] == {"random": 0.2, "greedy": 0.2, "minimax_depth2": 0.6}


def test_training_five_way_mix_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr("training.train.evaluate", lambda *args: [])
    train("double_dqn", seed=1, steps=5, output=tmp_path, opponent_mix="minimax246")
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert config["opponents"] == {
        "random": 0.2, "greedy": 0.2, "minimax_depth2": 0.2,
        "minimax_depth4": 0.2, "minimax_depth6": 0.2,
    }


def test_cli_passes_minimax_mix(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(main, "train", lambda *args: calls.append(args))
    monkeypatch.setattr(sys, "argv", [
        "main.py", "train", "--algorithm", "double_dqn", "--output", str(tmp_path),
        "--opponent-mix", "minimax2",
    ])
    main.main()
    assert calls == [("double_dqn", 1, 30000, tmp_path, None, "minimax2")]
