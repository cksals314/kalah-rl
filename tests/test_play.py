from environment.mancala_game import MancalaGame
import pytest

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
