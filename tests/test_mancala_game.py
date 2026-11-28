import random

import pytest

from environment.mancala_game import MancalaGame


def test_initial_state_and_extra_turn():
    game = MancalaGame()
    result = game.move(2)
    assert result.extra_turn
    assert game.current_player == 0
    assert game.board == [4, 4, 0, 5, 5, 5, 1, 4, 4, 4, 4, 4, 4, 0]
    assert game.observation(1) == game.board[7:] + game.board[:7]


def test_capture_and_terminal_sweep():
    game = MancalaGame()
    game.board = [0, 1, 0, 0, 0, 1, 20, 1, 1, 1, 4, 1, 1, 17]
    result = game.move(1)
    assert result.captured == 5
    assert game.board[6] == 25
    assert game.board[2] == game.board[10] == 0
    game = MancalaGame()
    game.board = [0, 0, 0, 0, 0, 1, 20, 1, 1, 1, 1, 1, 1, 21]
    game.move(5)
    assert game.terminated
    assert sum(game.board) == 48
    assert not any(game.board[:6] + game.board[7:13])
    assert game.legal_actions() == []
    with pytest.raises(ValueError):
        game.move(0)


def test_skip_opponent_store_and_reject_invalid_actions():
    game = MancalaGame()
    game.board = [0, 0, 0, 0, 0, 10, 0, 4, 4, 4, 4, 4, 4, 14]
    with pytest.raises(ValueError):
        game.move(0)
    game.move(5)
    assert game.board[13] == 14
    assert sum(game.board) == 48


def test_random_games_conserve_stones():
    rng = random.Random(12)
    for _ in range(30):
        game = MancalaGame()
        while not game.terminated:
            game.move(rng.choice(game.legal_actions()))
            assert sum(game.board) == 48
