"""Generate matching editable PPTX and PDF reports from recorded results."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pptx import Presentation
from pptx.util import Inches, Pt


TABLE = Path("results") / "tables" / "matches.csv"
FIGURES = Path("results") / "figures"
REPORTS = Path("reports")


def summary(rows: list[dict[str, str]], agent: str, opponent: str) -> str:
    selected = [row for row in rows if row["agent"] == agent and row["opponent"] == opponent]
    if not selected:
        raise ValueError(f"missing result: {agent} vs {opponent}")
    win = mean(float(row["win_rate"]) for row in selected)
    draw = mean(float(row["draw_rate"]) for row in selected)
    score = mean(float(row["mean_score_difference"]) for row in selected)
    return f"{agent} vs {opponent}: win {win:.1%}, draw {draw:.1%}, score diff {score:+.1f}"


def main() -> None:
    with TABLE.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    slides = [
        ("Kalah Reinforcement Learning",
         ["DQN and Double DQN against baseline opponents",
          "Three training seeds per algorithm; CPU experiments"], None),
        ("Game and methods",
         ["Kalah: 6 pits per player, 4 stones per pit, 48 stones total.",
          "State: 14 normalized values; 6 actions; invalid actions masked.",
          "MLP: 14-128-128-6. Random and Greedy opponents: 50% each.",
          "Terminal reward: final score difference divided by 48."], None),
        ("Training and evaluation",
         ["30,000 transitions per model; seeds 1, 2 and 3.",
          "Same replay, optimizer, target update, and exploration settings.",
          "Random: 100 games per seat; Greedy/Minimax: one per seat and seed.",
          "Deterministic repeats are not treated as independent samples.",
          "Minimax uses alpha-beta pruning and depth 4."], None),
        ("Performance against baselines",
         [summary(rows, algorithm, opponent)
          for opponent in ("random", "greedy", "minimax")
          for algorithm in ("dqn", "double_dqn")], None),
        ("Direct comparison",
         [summary(rows, "dqn", "double_dqn"),
          "Nine seed pairings, each with both seats.",
          "All rates shown are equally averaged over seeds and seats.",
          "Seat balancing does not remove any inherent first-player advantage.",
          "Seat-level results are available in results/tables/matches.csv."], None),
        ("Learning: episode reward",
         ["50-episode rolling mean for each algorithm and training seed."],
         FIGURES / "episode_reward.png"),
        ("Learning: loss",
         ["500-update rolling mean for each algorithm and training seed."],
         FIGURES / "loss.png"),
        ("Learning: random-opponent evaluation",
         ["Fixed evaluation conditions; 10 games per seat at each checkpoint.",
          "Shown values are seat-balanced win rates."],
         FIGURES / "evaluation.png"),
        ("Interpretation and limitations",
         ["Three seeds limit statistical confidence.",
          "Minimax is depth-limited and is not an optimal-play reference.",
          "Training uses Random and Greedy; Minimax evaluates generalization.",
          "Outcomes depend on training budget, settings and tie-breaking.",
          "These experiments do not establish an optimal Kalah strategy."], None),
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    presentation = Presentation()
    presentation.slide_width = Inches(12)
    presentation.slide_height = Inches(6.75)
    with PdfPages(REPORTS / "final_report.pdf") as pdf:
        for title, lines, image in slides:
            slide = presentation.slides.add_slide(presentation.slide_layouts[6])
            title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(11), Inches(0.7))
            title_box.text_frame.text = title
            title_box.text_frame.paragraphs[0].font.size = Pt(28)
            body = slide.shapes.add_textbox(Inches(0.7), Inches(1.0), Inches(10.7), Inches(2.8))
            for index, line in enumerate(lines):
                paragraph = body.text_frame.paragraphs[0] if index == 0 else body.text_frame.add_paragraph()
                paragraph.text = line
                paragraph.font.size = Pt(18)
                paragraph.space_after = Pt(8)
            if image is not None:
                slide.shapes.add_picture(str(image), Inches(2.3), Inches(2.3), width=Inches(7.4),
                                         height=Inches(4.1))
            fig = plt.figure(figsize=(12, 6.75))
            fig.text(0.042, 0.94, title, fontsize=22, va="top")
            for index, line in enumerate(lines):
                fig.text(0.06, 0.83 - index * 0.065, line, fontsize=13, va="top")
            if image is not None:
                ax = fig.add_axes((0.19, 0.04, 0.62, 0.59))
                ax.imshow(mpimg.imread(image))
                ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)
    presentation.save(REPORTS / "final_report.pptx")


if __name__ == "__main__":
    main()
