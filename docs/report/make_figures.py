"""The report's figures, from the aggregate tables in docs/report/tables/. No images, masks or per-case data.

Usage: python docs/report/make_figures.py      (needs matplotlib; writes docs/report/figures/*.png)
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, FIGURES = HERE / "tables", HERE / "figures"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#a6a6a6"  # categorical slots 1-3, and "other"
GROUP_COLOURS = {"B": BLUE, "in-domain": ORANGE, "baseline": AQUA, "public tool": GRAY}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "axes.edgecolor": "#bdbdbd", "xtick.color": MUTED, "ytick.color": TEXT, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white"})


def rows(name: str) -> list[dict]:
    with (DATA / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def training_curves() -> None:
    data = rows("training_curves.csv")
    models = list(dict.fromkeys(r["model"] for r in data))
    colours = dict(zip(models, (BLUE, ORANGE)))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, model in zip(axes[:2], models):
        mine = [r for r in data if r["model"] == model]
        epochs = [int(r["epoch"]) for r in mine]
        for key, style, label in (("train_loss", "-", "training loss"), ("val_loss", "--", "validation loss")):
            values = [float(r[key]) for r in mine]
            ax.plot(epochs, values, style, color=colours[model], linewidth=1.4, label=label)
        ax.set_title(model, loc="left")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (its own trainer's)")
        ax.grid(color=GRID, linewidth=0.6)
        ax.legend(frameon=False, loc="upper right")
    ax = axes[2]
    finals = {m: float([r for r in data if r["model"] == m][-1]["pseudo_dice_ema"]) for m in models}
    for model in models:
        mine = [r for r in data if r["model"] == model]
        epochs = [int(r["epoch"]) for r in mine]
        ema = [float(r["pseudo_dice_ema"]) for r in mine]
        ax.plot(epochs, ema, color=colours[model], linewidth=1.6, label=model)
        above = finals[model] >= max(finals.values())  # the higher end label goes above its line, the other below
        ax.annotate(f"{ema[-1]:.2f}", (epochs[-1], ema[-1]), xytext=(4, 6 if above else -7),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_title("Validation pseudo-Dice (moving average)", loc="left")
    ax.set_xlabel("epoch")
    ax.set_ylim(0.5, 1.0)
    ax.grid(color=GRID, linewidth=0.6)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "training_curves.png")
    plt.close(fig)


def bars(name: str, key: str, title: str, xlabel: str, out: str, xlim: tuple[float, float]) -> None:
    data = rows(name)
    fig, ax = plt.subplots(figsize=(7.2, 0.3 * len(data) + 0.9))
    for i, r in enumerate(reversed(data)):
        value = float(r[key])
        ax.barh(i, value, height=0.62, color=GROUP_COLOURS[r["group"]])
        if r["low"]:
            ax.errorbar(value, i, xerr=[[value - float(r["low"])], [float(r["high"]) - value]], fmt="none",
                        ecolor=TEXT, elinewidth=0.9, capsize=2.5)
        ax.text(min(value, xlim[1]) + 0.008 + (float(r["high"]) - value if r["high"] else 0), i, f"{value:.3f}",
                va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(data)), [r["model"] for r in reversed(data)])
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOURS.values()]
    ax.legend(handles, list(GROUP_COLOURS), frameon=False, loc="lower right", fontsize=8)
    fig.savefig(FIGURES / out)
    plt.close(fig)


def confusion_matrix(name: str, out: str, labels: list[str], title: str, xlabel: str, ylabel: str) -> None:
    summary = json.loads((DATA / name).read_text(encoding="utf-8"))
    counts = summary["confusion_matrix"]["counts"]
    totals = [sum(row) for row in counts]
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    shares = [[c / t if t else 0 for c in row] for row, t in zip(counts, totals)]
    ax.imshow(shares, cmap=BLUES, vmin=0, vmax=1)
    for i, row in enumerate(counts):
        for j, c in enumerate(row):
            ax.text(j, i, f"{c}\n{shares[i][j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if shares[i][j] > 0.45 else TEXT)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), [f"{lab}  (n {t})" for lab, t in zip(labels, totals)])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(FIGURES / out)
    plt.close(fig)


def level_naming(name: str, out: str) -> None:
    """B's name for each whole-spine vertebra against the truth, out of fold: rows are the true levels, columns how
    many levels B's name is off (- = named higher up the spine), cells the share of subjects."""
    summary = json.loads((DATA / name).read_text(encoding="utf-8"))["whole_spine"]["structures"]
    columns = ["<= -3", "-2", "-1", "right", "+1", "+2", ">= +3", "unlabelled"]

    def column(offset: str) -> int:
        if offset == "none":
            return 7
        k = int(offset)
        return 3 + max(-3, min(3, k))

    levels = [key.split(" ", 1)[1] for key in summary if key.startswith("vertebra ")]
    counts = []
    for level in levels:
        row = [0] * len(columns)
        for offset, n in summary[f"vertebra {level}"]["offsets"].items():
            row[column(offset)] += n
        counts.append(row)
    totals = [sum(r) for r in counts]
    shares = [[c / t if t else 0 for c in r] for r, t in zip(counts, totals)]
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    ax.imshow(shares, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(counts):
        for j, c in enumerate(r):
            if c:
                ax.text(j, i, str(c), ha="center", va="center", fontsize=7,
                        color="white" if shares[i][j] > 0.45 else TEXT)
    ax.set_xticks(range(len(columns)), columns, fontsize=8)
    ax.set_yticks(range(len(levels)), [f"{lv}  (n {t})" for lv, t in zip(levels, totals)], fontsize=7.5)
    ax.set_xlabel("B's name against the true level (levels off; - = named higher up)")
    ax.set_ylabel("true vertebra (whole-spine, subjects with it labelled)")
    ax.set_title("Which level B names each vertebra, out of fold", loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(FIGURES / out)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    training_curves()
    bars("test_dice.csv", "macro_dice", "Macro Dice on CSpineSeg's 76 test exams (95% intervals)", "macro Dice",
         "test_dice.png", (0, 1.0))
    bars("level_accuracy.csv", "level_accuracy", "Level accuracy against the human level points (75 exams)",
         "share of level points named right", "level_accuracy.png", (0, 1.06))
    if (DATA / "lumbar_check_summary.json").exists():
        level_naming("lumbar_check_summary.json", "level_naming_whole_spine.png")
    if (DATA / "disc_grading_summary.json").exists():
        confusion_matrix("disc_grading_summary.json", "disc_grading_confusion.png", ["1", "2", "3", "4", "5"],
                         "Pfirrmann grade, out of fold", "predicted grade", "true grade")


if __name__ == "__main__":
    main()
