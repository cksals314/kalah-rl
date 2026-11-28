import csv
import math

import pytest

import model_comparison as comparison


def complete_results():
    return [
        comparison.SeatResult(steps, algorithm, seed, opponent, seat,
                              100 if opponent == "random" else 1, (seed - 1) / 2)
        for steps in (30_000, 100_000)
        for algorithm in comparison.ALGORITHMS
        for opponent in comparison.OPPONENTS
        for seed in comparison.SEEDS
        for seat in (0, 1)
    ]


def test_summary_uses_seat_balanced_seed_rates_and_t_interval():
    records = complete_results()
    index = next(i for i, row in enumerate(records)
                 if row.steps == 30_000 and row.algorithm == "dqn"
                 and row.opponent == "greedy" and row.seed == 1 and row.seat == 1)
    old = records[index]
    records[index] = comparison.SeatResult(old.steps, old.algorithm, old.seed, old.opponent, old.seat, 1, 1)
    summaries = comparison.summarize(records)
    row = next(row for row in summaries if row.steps == 30_000
               and row.algorithm == "dqn" and row.opponent == "greedy")
    assert len(summaries) == 20
    assert (row.seed1_win_rate_pct, row.seed2_win_rate_pct, row.seed3_win_rate_pct) == (50, 50, 100)
    assert row.mean_win_rate_pct == pytest.approx(200 / 3)
    assert row.ci95_margin_pct_points == pytest.approx(comparison.T_95_DF2 * (50 / math.sqrt(3)) / math.sqrt(3))
    assert row.games == 6 and row.seeds == 3
    random_row = next(row for row in summaries if row.opponent == "random")
    assert random_row.games == 600


def test_summary_rejects_missing_duplicate_and_wrong_game_counts():
    records = complete_results()
    with pytest.raises(ValueError, match="incomplete"):
        comparison.summarize(records[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        comparison.summarize(records + records[:1])
    first = records[0]
    records[0] = comparison.SeatResult(first.steps, first.algorithm, first.seed,
                                        first.opponent, first.seat, 1, first.win_rate)
    with pytest.raises(ValueError, match="game count"):
        comparison.summarize(records)


def test_missing_match_matrix_and_seat_scores(monkeypatch, tmp_path):
    class Model:
        pass

    class Opponent:
        pass

    def create(name, checkpoint=None, seed=0, minimax_depth=4):
        return Model() if name == "model" else Opponent()

    monkeypatch.setattr(comparison, "create_agent", create)
    monkeypatch.setattr(comparison, "play_match", lambda first, second: (30, 18))
    records, matches = comparison.evaluate_missing(tmp_path)
    assert len(records) == len(matches) == 24
    assert {(r.algorithm, r.seed, r.opponent, r.seat) for r in records} == {
        (algorithm, seed, f"minimax_depth{depth}", seat)
        for algorithm in comparison.ALGORITHMS for seed in comparison.SEEDS
        for depth in (2, 6) for seat in (0, 1)
    }
    assert all(r.win_rate == (1 if r.seat == 0 else 0) for r in records)
    assert all(row["model_score"] == (30 if row["seat"] == 0 else 18) for row in matches)


def test_existing_output_is_not_overwritten(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError):
        comparison.run(output)


def test_comparison_writes_table_and_preserves_input_results(monkeypatch, tmp_path):
    records = complete_results()
    baselines = [r for r in records if r.opponent in ("random", "greedy", "minimax_depth4")]
    depth_records = [r for r in records if r.steps == 100_000 and r.opponent.startswith("minimax_")]
    new_records = [r for r in records if r.steps == 30_000 and r.opponent in ("minimax_depth2", "minimax_depth6")]
    monkeypatch.setattr(comparison, "validate_models", lambda *args: [])
    monkeypatch.setattr(comparison, "read_baselines", lambda path, steps: [r for r in baselines if r.steps == steps])
    monkeypatch.setattr(comparison, "read_100k_depths", lambda path: depth_records)
    monkeypatch.setattr(comparison, "evaluate_missing",
                        lambda root: (new_records, [{"seed": r.seed, "seat": r.seat} for r in new_records]))
    output = tmp_path / "comparison"
    comparison.run(output)
    with (output / "win_rate_table.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 5
    assert rows[0]["games_per_model"] == "600"
    assert rows[1]["games_per_model"] == "6"
    assert rows[0]["dqn_30k"].startswith("50.0 \u00b1 ")
    assert {path.name for path in output.iterdir()} == {
        "new_30k_matches.csv", "summary.csv", "win_rate_table.csv", "experiment_config.json"
    }
