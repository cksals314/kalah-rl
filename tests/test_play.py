import sys
from pathlib import Path

from environment.mancala_game import MancalaGame
import pytest

import play
from play import HumanAgent, display_board


def test_human_input_retries_invalid_values(monkeypatch, capsys):
    game = MancalaGame()
    game.board[0] = 0
    inputs = iter(["bad", "6", "5"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    assert HumanAgent().select_action(game) == 1
    output = capsys.readouterr().out
    assert "Enter a number" in output
    assert "not a legal move" in output


@pytest.mark.parametrize("player", [0, 1])
def test_human_input_number_matches_reversed_pits(monkeypatch, player):
    game = MancalaGame()
    game.current_player = player
    monkeypatch.setattr("builtins.input", lambda _: "6")
    assert HumanAgent().select_action(game) == 0


@pytest.mark.parametrize("player", [0, 1])
def test_prompt_displays_all_pits_in_board_order(monkeypatch, player):
    game = MancalaGame()
    game.current_player = player
    game.board[7 * player] = 0
    game.board[7 * player + 3] = 0
    prompts = []

    def read_input(prompt):
        prompts.append(prompt)
        return "2"

    monkeypatch.setattr("builtins.input", read_input)
    assert HumanAgent().select_action(game) == 4
    assert prompts == ["Choose a pit (1-6), valid: [-, 5, 4, -, 2, 1]: "]


@pytest.mark.parametrize("player", [0, 1])
def test_initial_four_ends_in_store(monkeypatch, player):
    game = MancalaGame()
    game.current_player = player
    monkeypatch.setattr("builtins.input", lambda _: "4")
    result = game.move(HumanAgent().select_action(game))
    own = game.observation(player)
    assert own[:7] == [4, 4, 0, 5, 5, 5, 1]
    assert result.extra_turn
    assert game.current_player == player


@pytest.mark.parametrize(
    ("player", "upper", "lower"),
    [
        (0, "P2 pits (1 to 6): [12, 11, 10, 9, 8, 7]  store: 13",
         "P1 pits (6 to 1): [0, 1, 2, 3, 4, 5]  store: 6"),
        (1, "P1 pits (1 to 6): [5, 4, 3, 2, 1, 0]  store: 6",
         "P2 pits (6 to 1): [7, 8, 9, 10, 11, 12]  store: 13"),
    ],
)
def test_board_is_shown_from_player_perspective(player, upper, lower, capsys):
    game = MancalaGame()
    game.board = list(range(14))
    display_board(game, player)
    output = capsys.readouterr().out
    assert upper in output
    assert lower in output


@pytest.mark.parametrize(("name", "directory"), [
    ("double-dqn-minimax2", "minimax2_mix"),
    ("double-dqn-minimax246", "minimax246_mix"),
])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_preset_selects_requested_checkpoint(monkeypatch, capsys, name, directory, seed):
    class FinishedGame:
        terminated = True
        board = [0] * 14

    calls = []

    def fake_create(agent, checkpoint, random_seed, minimax_depth):
        calls.append((agent, checkpoint, random_seed, minimax_depth))
        return object()

    monkeypatch.setattr(play, "MancalaGame", FinishedGame)
    monkeypatch.setattr(play, "create_agent", fake_create)
    monkeypatch.setattr(sys, "argv", [
        "play.py", "--first", "human", "--second", name, "--second-model-seed", str(seed),
    ])
    play.main()
    assert calls == [("model", str(Path(play.__file__).resolve().parent / "checkpoints" / directory
                                   / f"double_dqn-seed{seed}" / "model.pt"), 2, 4)]
    assert f"P2 {name} seed: {seed}" in capsys.readouterr().out


def test_presets_can_use_independent_seeds(monkeypatch):
    class FinishedGame:
        terminated = True
        board = [0] * 14

    calls = []
    monkeypatch.setattr(play, "MancalaGame", FinishedGame)
    monkeypatch.setattr(play, "create_agent", lambda name, path, seed, minimax_depth: calls.append(path))
    monkeypatch.setattr(sys, "argv", [
        "play.py", "--first", "double-dqn-minimax2", "--first-model-seed", "2",
        "--second", "double-dqn-minimax246", "--second-model-seed", "3",
    ])
    play.main()
    assert Path(calls[0]).parts[-3:] == ("minimax2_mix", "double_dqn-seed2", "model.pt")
    assert Path(calls[1]).parts[-3:] == ("minimax246_mix", "double_dqn-seed3", "model.pt")


def test_preset_rejects_conflicting_checkpoint(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "play.py", "--first", "human", "--second", "double-dqn-minimax2",
        "--second-checkpoint", "other.pt",
    ])
    with pytest.raises(SystemExit) as exc:
        play.main()
    assert exc.value.code == 2


def test_model_seed_requires_preset(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "play.py", "--first", "human", "--first-model-seed", "2", "--second", "greedy",
    ])
    with pytest.raises(SystemExit) as exc:
        play.main()
    assert exc.value.code == 2
