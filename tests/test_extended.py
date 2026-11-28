import csv
import json

import pytest
import torch

import compare_checkpoints
import evaluate_extended
import experiments


def test_extended_evaluation_uses_baseline_protocol_without_overwrite(tmp_path, monkeypatch):
    root = tmp_path / "extended"
    output = tmp_path / "results" / "extended_100k" / "matches.csv"
    for algorithm in experiments.ALGORITHMS:
        for seed in experiments.SEEDS:
            directory = root / f"{algorithm}-seed{seed}"
            directory.mkdir(parents=True)
            metadata = {"algorithm": algorithm, "seed": seed, "steps": 100000}
            (directory / "config.json").write_text(
                json.dumps({**metadata, "epsilon_decay_steps": 24000}), encoding="utf-8"
            )
            torch.save(metadata, directory / "model.pt")

    def create_agent(name, checkpoint=None, seed=0):
        if name == "model":
            assert checkpoint is not None
            assert str(root) in checkpoint
        return name, checkpoint, seed

    def evaluate(agent, opponent, games):
        return [
            {"seat": seat, "games": games, "win_rate": 0.0, "draw_rate": 0.0,
             "loss_rate": 1.0, "mean_score_difference": -1.0}
            for seat in (0, 1)
        ]

    monkeypatch.setattr(experiments, "create_agent", create_agent)
    monkeypatch.setattr(experiments, "evaluate", evaluate)
    evaluate_extended.evaluate_extended(root, output)
    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 62
    for algorithm in experiments.ALGORITHMS:
        for opponent in ("random", "greedy", "minimax"):
            matches = [row for row in rows if row["agent"] == algorithm and row["opponent"] == opponent]
            assert len(matches) == 6
            assert {row["seat"] for row in matches} == {"0", "1"}
            assert {row["seed"] for row in matches} == {"1", "2", "3"}
            assert {row["games"] for row in matches} == {"100" if opponent == "random" else "1"}
    direct = [row for row in rows if row["agent"] == "dqn" and row["opponent"] == "double_dqn"]
    assert len(direct) == 18
    assert {(row["seed"], row["opponent_seed"], row["seat"]) for row in direct} == {
        (str(first), str(second), str(seat))
        for first in experiments.SEEDS for second in experiments.SEEDS for seat in (0, 1)
    }
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        evaluate_extended.evaluate_extended(root, output)
    assert output.read_bytes() == before


def test_extended_evaluation_rejects_missing_models_before_output(tmp_path):
    output = tmp_path / "output" / "matches.csv"
    with pytest.raises(FileNotFoundError):
        evaluate_extended.evaluate_extended(tmp_path / "missing", output)
    assert not output.exists()


def test_checkpoint_comparison_and_decay_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(compare_checkpoints, "ALGORITHMS", ("dqn",))
    monkeypatch.setattr(compare_checkpoints, "SEEDS", (1,))
    baseline = tmp_path / "baseline"
    extended = tmp_path / "extended"
    (baseline / "dqn-seed1").mkdir(parents=True)
    (extended / "dqn-seed1").mkdir(parents=True)
    previous = {
        "algorithm": "dqn", "seed": 1, "steps": 30000, "learning_rate": 0.0005,
        "gamma": 0.99, "batch_size": 64, "learning_starts": 1000, "replay_capacity": 50000,
        "target_update_interval": 500, "opponents": {"random": 0.5, "greedy": 0.5},
        "device": "cpu", "torch_version": str(torch.__version__),
    }
    config_path = tmp_path / "baseline.json"
    config_path.write_text(json.dumps({"runs": {"dqn-seed1": previous}}), encoding="utf-8")
    new_config = {**previous, "steps": 100000, "epsilon_decay_steps": 24000}
    new_config_path = extended / "dqn-seed1" / "config.json"
    new_config_path.write_text(json.dumps(new_config), encoding="utf-8")
    checkpoint = {"algorithm": "dqn", "seed": 1, "steps": 30000, "network": {"weight": torch.tensor([1.0])}}
    torch.save(checkpoint, baseline / "dqn-seed1" / "model.pt")
    extended_model = extended / "dqn-seed1" / "model-30000.pt"
    torch.save(checkpoint, extended_model)
    assert compare_checkpoints.compare_runs(baseline, extended, config_path)
    checkpoint["network"]["weight"] = torch.tensor([2.0])
    torch.save(checkpoint, extended_model)
    assert not compare_checkpoints.compare_runs(baseline, extended, config_path)
    new_config["epsilon_decay_steps"] = 80000
    new_config_path.write_text(json.dumps(new_config), encoding="utf-8")
    with pytest.raises(ValueError, match="epsilon_decay_steps"):
        compare_checkpoints.compare_runs(baseline, extended, config_path)
