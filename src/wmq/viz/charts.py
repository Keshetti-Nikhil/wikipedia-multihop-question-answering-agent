"""Six charts for the multi-hop QA bench. Palette 'Navigator Blue', unique here."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler

from wmq.data.generate import Question
from wmq.types import AgentResult

_COLORS = ("#03045E", "#0077B6", "#00B4D8", "#90E0EF", "#023E8A", "#48CAE4")
_BG, _GRID, _ACCENT = "#F5FBFE", "#CDE7F0", "#0077B6"


def _style() -> None:
    matplotlib.rcParams.update(
        {
            "figure.facecolor": _BG,
            "axes.facecolor": _BG,
            "savefig.facecolor": _BG,
            "axes.edgecolor": _GRID,
            "axes.grid": True,
            "grid.color": _GRID,
            "grid.alpha": 0.6,
            "axes.prop_cycle": cycler(color=list(_COLORS)),
            "font.size": 10,
            "axes.titlesize": 13,
        }
    )


def render_all(results: list[AgentResult], questions: list[Question], out: Path) -> None:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    names = [r.agent.value for r in results]

    def bars(vals: list[float], title: str, ylabel: str, fname: str) -> None:
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        ax.bar(names, vals, color=_COLORS[: len(names)])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=18, ha="right")
        ax.set(ylabel=ylabel, title=title)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=130)
        plt.close(fig)

    bars([r.accuracy for r in results], "Exact-match accuracy", "accuracy", "chart_1.png")
    bars(
        [r.hallucination_rate for r in results],
        "Hallucination rate (answered but wrong)",
        "rate",
        "chart_2.png",
    )
    bars(
        [r.answered_rate for r in results], "Answered rate (1 - abstention)", "rate", "chart_3.png"
    )
    bars(
        [r.avg_retrievals for r in results],
        "Average retrievals per question",
        "retrievals",
        "chart_4.png",
    )

    # 5. accuracy vs hop depth (the compounding curve)
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    hops = sorted({h for r in results for h in r.accuracy_by_hop})
    for i, r in enumerate(results):
        ys = [r.accuracy_by_hop.get(h, 0.0) for h in hops]
        ax.plot(hops, ys, marker="o", color=_COLORS[i], label=r.agent.value)
    ax.set(xlabel="hop depth", ylabel="accuracy", title="Accuracy decays with hop depth")
    ax.set_xticks(hops)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chart_5.png", dpi=130)
    plt.close(fig)

    # 6. question hop-depth distribution
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    counts = np.bincount([q.hops for q in questions])
    ax.bar(range(len(counts)), counts, color=_ACCENT)
    ax.set(xlabel="hop depth", ylabel="questions", title="Question hop-depth distribution")
    fig.tight_layout()
    fig.savefig(out / "chart_6.png", dpi=130)
    plt.close(fig)
