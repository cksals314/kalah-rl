import random

import pytest

from agents.baselines import GreedyAgent, MinimaxAgent, RandomAgent
from environment.mancala_env import MancalaEnv
from environment.mancala_game import MancalaGame


@pytest.mark.parametrize("agent", [RandomAgent(random.Random(1)), GreedyAgent(), MinimaxAgent()])
def test_baselines_choose_legal_moves_without_mutating_game(agent):
    game = MancalaGame()
    before = game.board.copy()
    assert agent.select_action(game) in game.legal_actions()
    assert game.board == before


def test_minimax_keeps_same_player_on_extra_turn():
    game = MancalaGame()
    game.board = [2, 2, 3, 8, 0, 0, 9, 4, 3, 4, 5, 0, 0, 8]
    game.current_player = 1
    assert MinimaxAgent(depth=3).select_action(game) == 2


def test_learner_gets_extra_turn_and_alternates_seats():
    env = MancalaEnv(seed=4)
    observation, info = env.reset()
    assert info["player"] == 0
    observation, reward, terminated, truncated, info = env.step(2)
    assert not terminated and not truncated and reward == 0
    assert env.game.current_player == 0
    assert observation[6] == 1 / 48
    _, info = env.reset()
    assert info["player"] == 1
    assert env.game.current_player == 1


def test_environment_terminal_reward_and_mask():
    env = MancalaEnv(seed=3)
    _, info = env.reset()
    while True:
        action = next(i for i, valid in enumerate(info["action_mask"]) if valid)
        observation, reward, terminated, _, info = env.step(action)
        if terminated:
            assert reward == pytest.approx(observation[6] - observation[13])
            assert not any(info["action_mask"])
            with pytest.raises(RuntimeError):
                env.step(0)
            break
        assert reward == 0
