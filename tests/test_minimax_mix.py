import csv
import json
import sys
from pathlib import Path

import pytest
import torch

import evaluate_minimax_mix as experiment
from environment.mancala_env import OPPONENT_MIXES


def prepare_inputs(root, baseline, opponent_mix="minimax2"):
    for seed in experiment.SEEDS:
        directory = root / f"double_dqn-seed{seed}"
        directory.mkdir(parents=True)
        metadata = {"algorithm": "double_dqn", "seed": seed, "steps": 100_000}
        config = {**metadata, "opponents": OPPONENT_MIXES[opponent_mix], "epsilon_decay_steps": 24_000}
        (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        torch.save(metadata, directory / "model.pt")
    with baseline.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "algorithm", "steps", "opponent", "mean_win_rate_pct", "ci95_margin_pct_points"
        ])
        writer.writeheader()
        for opponent in ("random", "greedy", "minimax_depth2", "minimax_depth4", "minimax_depth6"):
            writer.writerow({"algorithm": "double_dqn", "steps": "100000", "opponent": opponent,
                             "mean_win_rate_pct": 25, "ci95_margin_pct_points": 10})


@pytest.mark.parametrize("opponent_mix", ["minimax2", "minimax246"])
def test_mix_evaluation_uses_three_models_and_same_protocol(tmp_path, monkeypatch, opponent_mix):
    root = tmp_path / "models"
    baseline = tmp_path / "baseline.csv"
    output = tmp_path / "results"
    prepare_inputs(root, baseline, opponent_mix)
    monkeypatch.setattr(experiment, "create_agent", lambda name, path: path)

    def fake_matches(models):
        assert {model["seed"] for model in models} == {1, 2, 3}
        rows = []
        for model in models:
            for opponent, depth in (("random", None), ("greedy", None),
                                    ("minimax", 2), ("minimax", 4), ("minimax", 6)):
                for seat in (0, 1):
                    rows.append({
                        "agent": model["algorithm"], "training_steps": model["training_steps"],
                        "seed": model["seed"], "opponent": opponent, "opponent_depth": depth,
                        "seat": seat, "games": 100 if opponent == "random" else 1,
                        "win_rate": 1.0 if seat == 0 else 0.0, "draw_rate": 0.0,
                        "loss_rate": 0.0 if seat == 0 else 1.0, "mean_score_difference": 0.0,
                    })
        return rows

    monkeypatch.setattr(experiment, "run_matches", fake_matches)
    experiment.evaluate_mix(root, baseline, output, opponent_mix)
    with (output / "matches.csv").open(newline="", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 30
    with (output / "comparison.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 5
    assert all(float(row["mix_win_rate_pct"]) == 50 for row in rows)
    assert all(float(row["difference_pct_points"]) == 25 for row in rows)
    assert all(int(row["games_per_seed"]) == (200 if row["opponent"] == "random" else 2) for row in rows)
    config = json.loads((output / "experiment_config.json").read_text(encoding="utf-8"))
    assert config["training_opponents"] == OPPONENT_MIXES[opponent_mix]
    before = (output / "matches.csv").read_bytes()
    with pytest.raises(FileExistsError):
        experiment.evaluate_mix(root, baseline, output, opponent_mix)
    assert (output / "matches.csv").read_bytes() == before


def test_mix_evaluation_rejects_wrong_training_conditions(tmp_path):
    root = tmp_path / "models"
    baseline = tmp_path / "baseline.csv"
    prepare_inputs(root, baseline)
    path = root / "double_dqn-seed1" / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["opponents"] = OPPONENT_MIXES["standard"]
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="training conditions"):
        experiment.evaluate_mix(root, baseline, tmp_path / "results")
    assert not (tmp_path / "results").exists()


def test_cli_accepts_separate_output_directory(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(experiment, "evaluate_mix", lambda *args: calls.append(args))
    monkeypatch.setattr(sys, "argv", [
        "evaluate_minimax_mix.py", "--opponent-mix", "minimax246", "--output", str(tmp_path / "new-results"),
    ])
    experiment.main()
    assert calls == [(Path("checkpoints") / "minimax246_mix", experiment.BASELINE,
                      tmp_path / "new-results", "minimax246")]
