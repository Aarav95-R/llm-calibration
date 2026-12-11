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


def shift_coverage_grid(
    summary: pd.DataFrame,
    pairs: Sequence[Sequence[str]],
    target_coverage: float,
) -> Figure:
    """Coverage on a target category when calibrating on different source categories.

    One panel per ``(shifted source, target)`` pair. For each model it shows the
    target's coverage when the threshold is calibrated on the target category
    itself (exchangeable control), on all questions, and on the shifted source.

    Args:
        summary: rows of ``shift_summary.csv`` for one score / alpha / prompt
            format, with ``model``, ``label``, ``source``, ``target``,
            ``coverage_mean`` and ``coverage_std``.
        pairs: ``[source, target]`` pairs to show, one panel each.
        target_coverage: nominal ``1 - alpha``.
    """
    models = list(dict.fromkeys(summary["model"]))
    labels = [summary.loc[summary["model"] == m, "label"].iloc[0] for m in models]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, len(pairs), figsize=(4.2 * len(pairs), 3.0), sharey=True, squeeze=False
        )
        for j, (src, tgt) in enumerate(pairs):
            ax = axes[0, j]
            ax.axhline(target_coverage, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
            series = [
                (tgt, f"calibrated on {tgt} (no shift)", BLUE, "o", -0.18),
                ("all", "calibrated on all subjects", AQUA, "^", 0.0),
                (src, f"calibrated on {src} (shift)", ORANGE, "s", 0.18),
            ]
            for source, name, color, marker, dx in series:
                d = summary[(summary["source"] == source) & (summary["target"] == tgt)]
                d = d.set_index("model").loc[models]
                ax.errorbar(
                    np.arange(len(models)) + dx,
                    d["coverage_mean"],
                    yerr=d["coverage_std"],
                    fmt=marker,
                    color=color,
                    markersize=6,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    elinewidth=1.2,
                    capsize=0,
                    label=name,
                    zorder=3,
                )
            ax.set_xticks(range(len(models)), labels)
            ax.set_title(f"test on {tgt}  (calibrate on {src} = shift)")
            ax.grid(axis="x", visible=False)
            if j == 0:
                ax.set_ylabel("coverage on test questions")
        handles = [
            plt.Line2D([], [], color=c, marker=mk, linestyle="none", markersize=6)
            for c, mk in ((BLUE, "o"), (AQUA, "^"), (ORANGE, "s"))
        ]
        fig.legend(
            handles,
            [
                "calibrated on the test category (no shift)",
                "calibrated on all subjects",
                "calibrated on the other category (shift)",
            ],
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(0.5, 1.0),
        )
        fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def selective_grid(
    panels: Sequence[tuple[str, pd.DataFrame, pd.DataFrame, float]],
    annotate_alphas: Sequence[float] = (0.05, 0.1, 0.2),
) -> Figure:
    """Accuracy on answered questions against the share of questions answered.

    Args:
        panels: ``(title, curve, points, full_accuracy)`` per model. ``curve`` has
            columns ``answer_rate`` and ``accuracy`` for the confidence-threshold
            baseline; ``points`` the same plus ``alpha`` for the conformal rule
            "answer only when the set has one answer"; ``full_accuracy`` is the
            accuracy when answering everything.
        annotate_alphas: alphas whose conformal points get a text label.
    """
    with plt.rc_context(STYLE):
        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.9), sharey=True, squeeze=False)
        for j, (title, curve, points, full_acc) in enumerate(panels):
            ax = axes[0, j]
            ax.plot(
                curve["answer_rate"],
                curve["accuracy"],
                color=BLUE,
                linewidth=2,
                label="answer if confidence ≥ threshold",
                zorder=2,
            )
            ax.plot(
                points["answer_rate"],
                points["accuracy"],
                linestyle="none",
                marker="s",
                markersize=5,
                color=ORANGE,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label="answer if conformal set has 1 answer",
                zorder=3,
            )
            for _, r in points[points["alpha"].isin(annotate_alphas)].iterrows():
                ax.annotate(
                    f"α={r['alpha']:g}",
                    (r["answer_rate"], r["accuracy"]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                    color=INK_2,
                )
            ax.plot([1.0], [full_acc], marker="o", markersize=5, color=INK_2, zorder=3)
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0.3, 1.01)
            ax.set_title(title)
            ax.set_xlabel("share of questions answered")
            if j == 0:
                ax.set_ylabel("accuracy on answered questions")
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


def summary_figure(
    calib: pd.DataFrame,
    coverage: pd.DataFrame,
    selective: pd.DataFrame,
    target_coverage: float,
) -> Figure:
    """Three-panel headline figure, one x position per model.

    Args:
        calib: columns ``label``, ``ece_before``, ``ece_after``, ``noise_floor``
            (and ``*_std`` for the first two).
        coverage: columns ``label``, ``random``, ``stem_to_hum``, ``hum_to_stem``
            (and ``*_std``): LAC coverage at ``target_coverage``.
        selective: columns ``label``, ``full_accuracy``, ``answered_accuracy``,
            ``answer_rate``.
        target_coverage: nominal coverage, drawn as a dashed line.
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
        x = np.arange(len(calib))

        ax = axes[0]
        ax.errorbar(
            x - 0.12,
            calib["ece_before"],
            yerr=calib["ece_before_std"],
            fmt="o",
            color=BLUE,
            markersize=6,
            label="raw model",
        )
        ax.errorbar(
            x + 0.12,
            calib["ece_after"],
            yerr=calib["ece_after_std"],
            fmt="s",
            color=ORANGE,
            markersize=6,
            label="after temperature scaling",
        )
        ax.plot(
            x + 0.12,
            calib["noise_floor"],
            linestyle="none",
            marker="_",
            markersize=14,
            color=INK_2,
            label="ECE of a perfectly calibrated model (noise floor)",
        )
        ax.set_ylim(0, 0.25)
        ax.set_ylabel("expected calibration error")
        ax.set_title("1. Over-confident; scaling helps")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7)

        ax = axes[1]
        ax.axhline(target_coverage, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
        for col, name, color, marker, dx in (
            ("random", "random split", BLUE, "o", -0.18),
            ("stem_to_hum", "calibrate STEM → test humanities", ORANGE, "s", 0.0),
            ("hum_to_stem", "calibrate humanities → test STEM", AQUA, "^", 0.18),
        ):
            ax.errorbar(
                x + dx,
                coverage[col],
                yerr=coverage[f"{col}_std"],
                fmt=marker,
                color=color,
                markersize=6,
                label=name,
            )
        ax.set_ylim(0.78, 1.0)
        ax.set_ylabel(f"coverage of {target_coverage:.0%} conformal sets")
        ax.set_title("2. Guarantee holds, until subjects shift")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7)

        ax = axes[2]
        ax.plot(
            x,
            selective["full_accuracy"],
            linestyle="none",
            marker="o",
            color=INK_2,
            markersize=6,
            label="answer every question",
        )
        ax.plot(
            x,
            selective["answered_accuracy"],
            linestyle="none",
            marker="s",
            color=ORANGE,
            markersize=6,
            label="answer only if set has 1 answer",
        )
        for xi, (acc, rate) in enumerate(
            zip(selective["answered_accuracy"], selective["answer_rate"], strict=True)
        ):
            ax.annotate(
                f"answers {rate:.0%}",
                (xi, acc),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=INK_2,
            )
        ax.set_ylim(0.4, 1.0)
        ax.set_ylabel("accuracy on answered questions")
        ax.set_title("3. Abstaining buys accuracy")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7)

        for ax in axes:
            ax.set_xticks(x, calib["label"])
            ax.set_xlim(-0.5, len(x) - 0.5)
            ax.grid(axis="x", visible=False)
        fig.tight_layout()
    return fig
