import pytest
import torch

from agents.dqn import DQNAgent, QNetwork, target_values
from environment.mancala_game import MancalaGame


@pytest.mark.parametrize(("double", "expected"), [(False, 3.0), (True, 2.0)])
def test_target_calculation_masks_and_terminal(double, expected):
    rewards = torch.tensor([1.0, -0.5])
    done = torch.tensor([False, True])
    masks = torch.tensor([[True, True, False], [False, False, False]])
    online = torch.tensor([[9.0, 1.0, 100.0], [1.0, 2.0, 3.0]])
    target = torch.tensor([[2.0, 4.0, 200.0], [1.0, 2.0, 3.0]])
    actual = target_values(rewards, done, masks, online, target, 0.5, double)
    assert actual.tolist() == pytest.approx([expected, -0.5])


def test_missing_nonterminal_mask_rejected():
    with pytest.raises(ValueError):
        target_values(torch.zeros(1), torch.tensor([False]), torch.zeros((1, 6), dtype=torch.bool),
                      torch.zeros((1, 6)), torch.zeros((1, 6)), 0.99, False)


def test_agent_masks_invalid_action():
    network = QNetwork()
    for parameter in network.parameters():
        torch.nn.init.zeros_(parameter)
    game = MancalaGame()
    game.board[0] = 0
    assert DQNAgent(network).select_action(game) == 1
