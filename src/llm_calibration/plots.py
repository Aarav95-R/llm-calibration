"""Matplotlib figures for the report (no torch; runs on CPU from cached logits).

Colours: categorical slots 1–4 of a validated colour-blind-safe palette, in a
fixed order. Slots 2–4 are below 3:1 contrast on white, so every series also
differs in marker shape or line style, and every plotted number is also written
to a CSV table.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed (CI, headless)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from llm_calibration.metrics import reliability_bins  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
# Fixed category -> (colour, marker); colour never depends on rank or filtering.
CATEGORY_STYLE = {
    "STEM": (BLUE, "o"),
    "humanities": (ORANGE, "s"),
    "social sciences": (AQUA, "^"),
    "other": (YELLOW, "D"),
}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

STYLE = {
    "font.size": 9,
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
}


@dataclass(frozen=True)
class ReliabilitySeries:
    """One curve on a reliability diagram."""

    label: str
    probs: NDArray[np.float64]
    color: str
    marker: str
    linestyle: str


def _reliability_axes(
    ax: Axes,
    ax_hist: Axes,
    series: Sequence[ReliabilitySeries],
    labels: NDArray[np.int64],
    n_bins: int,
    min_count: int,
) -> None:
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    edges = np.linspace(0, 1, n_bins + 1)
    for s in series:
        b = reliability_bins(s.probs, labels, n_bins=n_bins, strategy="uniform")
        keep = b.counts >= min_count
        ax.plot(
            b.mean_confidence[keep],
            b.accuracy[keep],
            color=s.color,
            marker=s.marker,
            markersize=4.5,
            linewidth=2,
            linestyle=s.linestyle,
            label=s.label,
            zorder=3,
        )
        ax_hist.hist(
            s.probs.max(axis=1),
            bins=edges,
            histtype="step",
            color=s.color,
            linewidth=1.5,
            linestyle=s.linestyle,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax_hist.set_xlim(0, 1)
    ax_hist.set_yticks([])
    ax_hist.grid(False)


def reliability_grid(
    panels: Sequence[tuple[str, Sequence[ReliabilitySeries], NDArray[np.int64]]],
    n_bins: int = 15,
    min_count: int = 20,
    suptitle: str | None = None,
) -> Figure:
    """Reliability diagrams side by side, each with a confidence histogram below.

    Each panel plots accuracy against mean confidence per equal-width bin. A
    perfectly calibrated model lies on the dashed diagonal; points *below* it
    mean over-confidence (the model is right less often than it claims). Bins
    with fewer than ``min_count`` questions are hidden because their accuracy
    is too noisy to read; the histogram shows where the questions actually are.

    Args:
        panels: ``(title, series, labels)`` per panel.
        n_bins: number of equal-width confidence bins.
        min_count: hide bins with fewer questions than this.
        suptitle: optional figure title.
    """
    with plt.rc_context(STYLE):
        n = len(panels)
        fig, axes = plt.subplots(
            2,
            n,
            figsize=(2.6 * n, 3.6),
            gridspec_kw={"height_ratios": [3, 0.8], "hspace": 0.08},
            sharex="col",
            squeeze=False,
        )
        for j, (title, series, labels) in enumerate(panels):
            ax, ax_hist = axes[0, j], axes[1, j]
            _reliability_axes(ax, ax_hist, series, labels, n_bins, min_count)
            ax.set_title(title)
            ax_hist.set_xlabel("confidence (top answer)")
            if j == 0:
                ax.set_ylabel("accuracy")
                ax_hist.set_ylabel("count", labelpad=8)
            else:
                ax.set_yticklabels([])
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", ncol=len(names), bbox_to_anchor=(0.5, 1.02))
        if suptitle:
            fig.suptitle(suptitle, y=1.09, color=INK)
    return fig


def subject_coverage_grid(
    panels: Sequence[tuple[str, pd.DataFrame]],
    target: float,
    row_labels: Sequence[str],
) -> Figure:
    """Per-subject coverage against per-subject accuracy, one panel per model x score.

    Each dot is one MMLU subject. The marginal guarantee only promises coverage
    ``target`` *on average over all questions*; this shows how unevenly that
    average is shared out. If hard subjects (low accuracy, left) sit below the
    line, the guarantee is being paid for by easy subjects over-covering.

    Args:
        panels: ``(title, frame)`` in row-major order; frame has columns
            ``subject_accuracy``, ``coverage``, ``category``. ``len(panels)``
            must be a multiple of ``len(row_labels)``.
        target: nominal coverage ``1 - alpha`` (drawn as a dashed line).
        row_labels: label for each row (e.g. the score name).
    """
    n_rows = len(row_labels)
    n_cols = len(panels) // n_rows
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(2.6 * n_cols, 2.5 * n_rows),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for i, (title, df) in enumerate(panels):
            ax = axes[i // n_cols, i % n_cols]
            ax.axhline(target, color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
            for cat, (color, marker) in CATEGORY_STYLE.items():
                d = df[df["category"] == cat]
                ax.scatter(
                    d["subject_accuracy"],
                    d["coverage"],
                    s=18,
                    color=color,
                    marker=marker,
                    edgecolors="white",
                    linewidths=0.6,
                    label=cat,
                    zorder=3,
                )
            if i // n_cols == 0:
                ax.set_title(title)
            if i % n_cols == 0:
                ax.set_ylabel(f"{row_labels[i // n_cols]}\ncoverage per subject")
            if i // n_cols == n_rows - 1:
                ax.set_xlabel("model accuracy on subject")
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", ncol=len(names), bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def set_size_grid(
    panels: Sequence[tuple[str, dict[str, NDArray[np.float64]]]],
) -> Figure:
    """Distribution of prediction-set sizes (0-4), one panel per model.

    Args:
        panels: ``(title, {series name: fractions for sizes 0..4})``; at most two
            series per panel (blue then orange).
    """
    colors = [BLUE, ORANGE]
    hatches = ["", "////"]
    with plt.rc_context(STYLE):
        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.4), sharey=True, squeeze=False)
        for j, (title, series) in enumerate(panels):
            ax = axes[0, j]
            width = 0.38
            for s_i, (name, frac) in enumerate(series.items()):
                x = np.arange(len(frac)) + (s_i - 0.5) * (width + 0.02)
                ax.bar(
                    x,
                    frac,
                    width=width,
                    color=colors[s_i],
                    hatch=hatches[s_i],
                    edgecolor="white",
                    linewidth=0.8,
                    label=name,
                    zorder=3,
                )
            ax.set_xticks(range(5))
            ax.set_xlabel("set size")
            ax.set_title(title)
            ax.grid(axis="x", visible=False)
            if j == 0:
                ax.set_ylabel("share of test questions")
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", ncol=len(names), bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig
