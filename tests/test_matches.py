import random

from agents.baselines import GreedyAgent, RandomAgent
from evaluation.matches import evaluate, play_match


def test_match_and_seat_metrics():
    first, second = play_match(GreedyAgent(), RandomAgent(random.Random(1)))
    assert first + second == 48
    results = evaluate(GreedyAgent(), RandomAgent(random.Random(2)), 3)
    assert [row["seat"] for row in results] == [0, 1]
    for row in results:
        assert row["games"] == 3
        assert row["win_rate"] + row["draw_rate"] + row["loss_rate"] == 1
