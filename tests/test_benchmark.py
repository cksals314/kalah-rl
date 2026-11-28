import csv
import json

import pytest
import torch

import evaluate_benchmark


def _create_checkpoints(root):
    for steps, relative_root in evaluate_benchmark.TRAINING_BUDGETS:
        for algorithm in evaluate_benchmark.ALGORITHMS:
            for seed in evaluate_benchmark.SEEDS:
                directory = root / relative_root / f"{algorithm}-seed{seed}"
                directory.mkdir(parents=True)
                config = {"algorithm": algorithm, "seed": seed, "steps": steps}
                if steps == 100_000:
                    config["epsilon_decay_steps"] = 24_000
                (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
                torch.save(config, directory / "model.pt")


def test_benchmark_uses_one_consistent_protocol_and_refuses_overwrite(tmp_path, monkeypatch):
    root = tmp_path / "checkpoints"
    _create_checkpoints(root)

    def fake_create_agent(name, checkpoint=None, seed=0, minimax_depth=4):
        return {"name": name, "checkpoint": checkpoint, "seed": seed, "depth": minimax_depth}

    def fake_evaluate(agent, opponent, games):
        return [
            {
                "seat": seat,
                "games": games,
                "win_rate": 1.0 if seat == 0 else 0.0,
                "draw_rate": 0.0,
                "loss_rate": 0.0 if seat == 0 else 1.0,
                "mean_score_difference": 2.0 if seat == 0 else -2.0,
            }
            for seat in (0, 1)
        ]

    monkeypatch.setattr(evaluate_benchmark, "create_agent", fake_create_agent)
    monkeypatch.setattr(evaluate_benchmark, "evaluate", fake_evaluate)
    output = tmp_path / "results" / "benchmark"
    evaluate_benchmark.run_benchmark(root, output)

    with (output / "matches.csv").open(newline="", encoding="utf-8") as file:
        matches = list(csv.DictReader(file))
    with (output / "summary.csv").open(newline="", encoding="utf-8") as file:
        summaries = list(csv.DictReader(file))

    assert len(matches) == 120
    assert len(summaries) == 20
    assert {row["training_steps"] for row in matches} == {"30000", "100000"}
    assert {row["opponent_depth"] for row in matches if row["opponent"] == "minimax"} == {
        "2", "4", "6"
    }
    assert {row["games"] for row in matches if row["opponent"] == "random"} == {"100"}
    assert {row["games"] for row in matches if row["opponent"] != "random"} == {"1"}
    assert all(float(row["mean_win_rate"]) == 0.5 for row in summaries)
    assert all(float(row["ci95_half_width"]) == 0.0 for row in summaries)

    with pytest.raises(FileExistsError):
        evaluate_benchmark.run_benchmark(root, output)


def test_summary_confidence_interval_uses_seed_level_balanced_rates():
    rows = []
    for seed, rate in ((1, 1.0), (2, 0.0), (3, 0.0)):
        for seat in (0, 1):
            rows.append({
                "agent": "dqn",
                "training_steps": 30_000,
                "opponent": "minimax",
                "opponent_depth": 2,
                "seed": seed,
                "seat": seat,
                "games": 1,
                "win_rate": rate,
                "draw_rate": 0.0,
                "loss_rate": 1.0 - rate,
                "mean_score_difference": 1.0 if rate else -1.0,
            })

    summary = evaluate_benchmark.summarize_matches(rows)[0]
    assert summary["mean_win_rate"] == pytest.approx(1 / 3)
    assert summary["ci95_half_width"] == pytest.approx(1.434217576637, rel=1e-5)
