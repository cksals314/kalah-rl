import csv
import re

import matplotlib.pyplot as plt
from pptx import Presentation

import make_report


def test_report_generates_matching_slide_and_pdf_pages(tmp_path, monkeypatch):
    table = tmp_path / "matches.csv"
    with table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["agent", "opponent", "win_rate", "draw_rate",
                                                  "mean_score_difference"])
        writer.writeheader()
        for agent, opponent in [(a, b) for a in ("dqn", "double_dqn")
                                for b in ("random", "greedy", "minimax")] + [("dqn", "double_dqn")]:
            writer.writerow({"agent": agent, "opponent": opponent, "win_rate": 0.5,
                             "draw_rate": 0.1, "mean_score_difference": 3})
    figures = tmp_path / "figures"
    figures.mkdir()
    for name in ("episode_reward.png", "loss.png", "evaluation.png"):
        plt.imsave(figures / name, [[[1.0, 1.0, 1.0]]])
    reports = tmp_path / "reports"
    monkeypatch.setattr(make_report, "TABLE", table)
    monkeypatch.setattr(make_report, "FIGURES", figures)
    monkeypatch.setattr(make_report, "REPORTS", reports)
    make_report.main()
    presentation = Presentation(reports / "final_report.pptx")
    assert len(presentation.slides) == 9
    pdf = (reports / "final_report.pdf").read_bytes()
    assert len(re.findall(rb"/Type /Page\b", pdf)) == 9
