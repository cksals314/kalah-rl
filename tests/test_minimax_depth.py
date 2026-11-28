import csv
import json
import sys

import pytest
import torch

import main
import minimax_depth_experiment as experiment
import play
from agents.baselines import GreedyAgent, MinimaxAgent, RandomAgent
from agents.dqn import DQNAgent, QNetwork
from environment.mancala_game import MancalaGame
from evaluation.matches import create_agent


@pytest.mark.parametrize(("depth", "expected"), [(2, 2), (4, 5), (6, 5)])
def test_minimax_depth_preserves_game_and_original_choice(depth, expected):
    game = MancalaGame()
    before = game.board.copy()
    agent = MinimaxAgent(depth)
    action = agent.select_action(game)
    assert action == expected
    assert action in game.legal_actions()
    assert game.board == before
    assert game.current_player == 0
    assert agent.nodes_searched > 0
    nodes = agent.nodes_searched
    assert agent.select_action(game) == action
    assert agent.nodes_searched == nodes


@pytest.mark.parametrize("depth", [2, 4, 6])
def test_create_agent_passes_depth_only_to_minimax(depth):
    agent = create_agent("minimax", minimax_depth=depth)
    assert isinstance(agent, MinimaxAgent)
    assert agent.depth == depth
    assert isinstance(create_agent("greedy", minimax_depth=depth), GreedyAgent)
    assert isinstance(create_agent("random", minimax_depth=depth), RandomAgent)


def test_create_agent_minimax_default():
    agent = create_agent("minimax")
    assert isinstance(agent, MinimaxAgent)
    assert agent.depth == 4


@pytest.mark.parametrize(("first", "second", "options", "expected"), [
    ("human", "minimax", ["--second-minimax-depth", "2"], ["P2 Minimax depth: 2 plies"]),
    ("minimax", "human", ["--first-minimax-depth", "6"], ["P1 Minimax depth: 6 plies"]),
    ("minimax", "minimax", ["--first-minimax-depth", "2", "--second-minimax-depth", "6"],
     ["P1 Minimax depth: 2 plies", "P2 Minimax depth: 6 plies"]),
    ("human", "minimax", [], ["P2 Minimax depth: 4 plies"]),
])
def test_play_depth_options_are_independent(monkeypatch, capsys, first, second, options, expected):
    class FinishedGame:
        terminated = True
        board = [0] * 14

    monkeypatch.setattr(play, "MancalaGame", FinishedGame)
    monkeypatch.setattr(sys, "argv", ["play.py", "--first", first, "--second", second, *options])
    play.main()
    output = capsys.readouterr().out
    for line in expected:
        assert line in output


def test_evaluate_cli_passes_separate_minimax_depths(monkeypatch, tmp_path):
    calls = []

    def fake_create(name, checkpoint=None, seed=0, minimax_depth=4):
        calls.append((name, minimax_depth))
        return create_agent(name, checkpoint, seed, minimax_depth)

    monkeypatch.setattr(main, "create_agent", fake_create)
    monkeypatch.setattr(main, "evaluate", lambda *args: [{"seat": 0}])
    monkeypatch.setattr(sys, "argv", [
        "main.py", "evaluate", "--agent", "minimax", "--opponent", "minimax",
        "--agent-minimax-depth", "2", "--opponent-minimax-depth", "6",
        "--output", str(tmp_path / "eval.csv"),
    ])
    main.main()
    assert calls == [("minimax", 2), ("minimax", 6)]


@pytest.mark.parametrize("algorithm", ["dqn", "double_dqn"])
def test_model_action_unchanged_by_minimax_option(tmp_path, algorithm):
    checkpoint = tmp_path / "model.pt"
    network = QNetwork()
    torch.save({"network": network.state_dict(), "algorithm": algorithm}, checkpoint)
    default = create_agent("model", str(checkpoint))
    with_depth = create_agent("model", str(checkpoint), minimax_depth=6)
    assert isinstance(default, DQNAgent) and isinstance(with_depth, DQNAgent)
    game = MancalaGame()
    assert default.select_action(game) == with_depth.select_action(game)


def test_summary_uses_minimax_perspective_and_weights_timing_by_decisions():
    matches = [
        experiment.Match("rl_vs_minimax", "dqn", 1, None, "minimax", 2, 0,
                         30, 18, 12, "win", 0, None, 0, 1, 2.0, 7),
        experiment.Match("rl_vs_minimax", "dqn", 1, None, "minimax", 2, 1,
                         20, 28, -8, "loss", 0, None, 0, 3, 10.0, 21),
    ]
    summary = next(row for row in experiment.summarize(matches) if row["experiment"] == "rl_vs_minimax")
    assert (summary["wins"], summary["losses"], summary["mean_score_difference"]) == (1, 1, -2)
    assert summary["mean_minimax_decision_time_ms"] == 8
    assert summary["total_minimax_search_nodes"] == 28


def test_experiment_generates_exact_match_matrix_and_never_overwrites(tmp_path, monkeypatch):
    class FakeAgent:
        def select_action(self, game):
            return game.legal_actions()[0]

    models = {(algorithm, seed): FakeAgent() for algorithm in experiment.ALGORITHMS for seed in experiment.SEEDS}
    monkeypatch.setattr(experiment, "load_models", lambda root: (models, []))

    def choose(self, game):
        self.nodes_searched = 7
        return game.legal_actions()[0]

    def fake_match(first, second):
        game = MancalaGame()
        for agent in (first, second):
            if isinstance(agent, experiment.MeasuredMinimax):
                agent.select_action(game)
        return 27, 21

    monkeypatch.setattr(MinimaxAgent, "select_action", choose)
    monkeypatch.setattr(experiment, "play_match", fake_match)
    output = tmp_path / "minimax_depth"
    experiment.run_experiment(tmp_path / "models", output)
    with (output / "matches.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 48
    rl = [row for row in rows if row["experiment"] == "rl_vs_minimax"]
    assert len(rl) == 36
    assert {(r["agent"], int(r["agent_seed"]), int(r["opponent_depth"]), int(r["agent_seat"]))
            for r in rl} == {
        (algorithm, seed, depth, seat) for algorithm in experiment.ALGORITHMS
        for seed in experiment.SEEDS for depth in experiment.DEPTHS for seat in (0, 1)
    }
    direct = [row for row in rows if row["experiment"] == "minimax_vs_minimax"]
    assert len(direct) == 6
    assert {(int(r["agent_depth"]), int(r["opponent_depth"]), int(r["agent_seat"])) for r in direct} == {
        (first, second, seat) for first, second in experiment.PAIRS for seat in (0, 1)
    }
    greedy = [row for row in rows if row["experiment"] == "minimax_vs_greedy"]
    assert {(int(r["agent_depth"]), int(r["agent_seat"])) for r in greedy} == {
        (depth, seat) for depth in experiment.DEPTHS for seat in (0, 1)
    }
    with (output / "summary.csv").open(newline="", encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    assert len(summary) == 18
    first = next(r for r in summary if r["experiment"] == "rl_vs_minimax"
                 and r["minimax_depth"] == "2" and r["opponent"] == "dqn")
    assert (first["games"], first["wins"], first["draws"], first["losses"]) == ("6", "3", "0", "3")
    assert first["minimax_decisions"] == "6"
    assert first["total_minimax_search_nodes"] == "42"
    assert json.loads((output / "experiment_config.json").read_text(encoding="utf-8"))["evaluation"]["games_total"] == 48
    assert {p.name for p in (output / "figures").iterdir()} == {
        "win_rate_by_depth.png", "score_difference_by_depth.png", "decision_time_by_depth.png"
    }
    before = (output / "matches.csv").read_bytes()
    with pytest.raises(FileExistsError):
        experiment.run_experiment(tmp_path / "models", output)
    assert (output / "matches.csv").read_bytes() == before
