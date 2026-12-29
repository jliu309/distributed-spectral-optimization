"""Plot the two first-visit decisions in the README using live solver output."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter
from quickstart import first_visits

INK = "#15283B"
MUTED = "#495D70"
ERROR = "#285A9F"
MARGIN = "#BBD6F2"


def draw(output: Path) -> None:
    fig = Figure(figsize=(11, 4.7), facecolor="white")
    ax = fig.add_axes((0.16, 0.16, 0.66, 0.51))
    fig.text(
        0.032,
        0.89,
        "When can a node safely update the network?",
        color=INK,
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.032,
        0.805,
        "Accept when the predicted decrease covers both parts of the bar.",
        fontsize=12,
        color=MUTED,
    )
    ax.set(xlim=(0, 31000), ylim=(-0.60, 1.72))
    ax.set_xticks(range(0, 30001, 5000))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="x", length=0, colors=MUTED, labelsize=10)
    ax.set_xlabel("Decrease in spectral cost", fontsize=11, color=MUTED, labelpad=8)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DEE6EE", linewidth=0.8)
    for y, step in zip((1, 0), first_visits(), strict=True):
        predicted = -step["model_value"]
        bound = step["gossip_margin"]
        margin = step["certificate_decrease_margin"]
        ax.barh(y, bound, height=0.41, color=ERROR)
        ax.barh(y, margin, left=bound, height=0.41, color=MARGIN)
        for x, value, color in [
            (bound / 2, bound, "white"),
            (bound + margin / 2, margin, INK),
        ]:
            ax.text(
                x,
                y,
                f"{value:,.0f}",
                va="center",
                ha="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )
        ax.vlines(predicted, y - 0.28, y + 0.3, linewidth=4.2, color="white")
        ax.vlines(predicted, y - 0.28, y + 0.3, linewidth=2.3, color=INK)
        ax.text(
            predicted,
            y + 0.4,
            f"Predicted  {predicted:,.0f}",
            color=INK,
            va="center",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
        ax.text(
            -1200,
            y + 0.05,
            str(step["pairwise_events_epoch"]),
            va="center",
            ha="right",
            color=INK,
            fontsize=16,
            fontweight="bold",
        )
        ax.text(
            -1200,
            y - 0.17,
            "averages",
            va="center",
            ha="right",
            color=MUTED,
            fontsize=11,
        )
        decision, color = (
            ("Accept", "#006951") if step["accepted"] else ("Reject", "#A33A1F")
        )
        ax.text(
            32000,
            y + 0.05,
            decision,
            color=color,
            fontsize=14,
            fontweight="bold",
            va="center",
        )
        ax.text(
            32000,
            y - 0.17,
            f"Need {bound + margin:,.0f}",
            va="center",
            color=MUTED,
            fontsize=11,
        )
    for x, label, color in [
        (0.032, "Error bound", ERROR),
        (0.25, "Required margin", MARGIN),
    ]:
        fig.text(x, 0.72, "■", color=color, fontsize=15, va="center")
        fig.text(x + 0.023, 0.72, label, color=INK, fontsize=11, va="center")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/decision.png"))
    draw(parser.parse_args().output)
