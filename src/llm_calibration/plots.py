"""Matplotlib figures for the report (no torch; runs on CPU from cached logits).

Colours: categorical slots 1–2 of a validated colour-blind-safe palette
(blue = before, orange = after temperature scaling). Orange is below 3:1
contrast on white, so the two series also differ in marker shape and line
style, and every plotted number is also written to a CSV table.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed (CI, headless)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from llm_calibration.metrics import reliability_bins  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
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
