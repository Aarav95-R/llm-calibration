"""Phase 6a: conformal coverage when calibration and test subjects differ.

The coverage guarantee needs calibration and test questions to be exchangeable.
Here we break that on purpose: calibrate on one MMLU category (e.g. STEM) and
test on another (e.g. humanities). Same random three-way split as Phases 4-5,
restricted by category:

* temperature T is fit on ``fit_t`` questions from the *source* category,
* the conformal threshold on ``cal`` questions from the *source* category,
* everything is measured on ``test`` questions from the *target* category.

Source == target is the in-distribution control (exchangeable, so theory
applies); source ``all`` is the Phase 5 setting (calibrate on everything).

Outputs (results/):
    tables/shift_per_seed.csv       model x source x target x score x alpha x seed
    tables/shift_summary.csv        mean/std over seeds
    tables/shift_temperature.csv    ECE on target with T from source vs target
    figures/shift_coverage_<fmt>.png

Usage:
    python experiments/shift_analysis.py --config configs/analysis.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_calibration.analysis import load_analysis_config, load_model_data
from llm_calibration.conformal import SCORE_FUNCTIONS, conformal_quantile, prediction_sets
from llm_calibration.metrics import expected_calibration_error, fit_temperature, softmax
from llm_calibration.plots import shift_coverage_grid
from llm_calibration.splits import three_way_split

EXCL_MORAL = "humanities excl. moral_scenarios"


def in_group(category: np.ndarray, subject: np.ndarray, group: str) -> np.ndarray:
    """Boolean mask of questions in an MMLU category.

    ``all`` = every question. ``humanities excl. moral_scenarios`` drops the one
    large, oddly formatted humanities subject (each question pairs two scenarios),
    to check whether that subject alone drives the shift.
    """
    if group == "all":
        return np.ones(len(category), dtype=bool)
    if group == EXCL_MORAL:
        return (category == "humanities") & (subject != "moral_scenarios")
    return category == group


def main() -> None:
    """Run the category-shift analysis for every model in the config."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/analysis.yaml")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    cfg = load_analysis_config(args.config)
    ccfg, scfg = cfg["conformal"], cfg["shift"]
    tables = Path(args.results_dir) / "tables"
    figures = Path(args.results_dir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    rows, t_rows = [], []
    for m in cfg["models"]:
        d = load_model_data(cfg["cache_dir"], m["short_name"], m["label"], cfg["split"])
        z, y, cat, sub = d.logits, d.labels, d.category, d.subject
        n = len(y)
        for seed in range(cfg["n_seeds"]):
            sp = three_way_split(n, seed, tuple(cfg["fractions"]))
            temps = {}
            for g in dict.fromkeys([*scfg["sources"], *scfg["targets"]]):
                fit = sp["fit_t"][in_group(cat[sp["fit_t"]], sub[sp["fit_t"]], g)]
                temps[g] = fit_temperature(z[fit], y[fit])
            for src in scfg["sources"]:
                cal = sp["cal"][in_group(cat[sp["cal"]], sub[sp["cal"]], src)]
                p_cal = softmax(z[cal], temps[src])
                for tgt in scfg["targets"]:
                    test = sp["test"][in_group(cat[sp["test"]], sub[sp["test"]], tgt)]
                    p_test = softmax(z[test], temps[src])
                    t_rows.append(
                        {
                            **d.ident(),
                            "seed": seed,
                            "source": src,
                            "target": tgt,
                            "t_source": temps[src],
                            "t_target": temps[tgt],
                            "ece_with_source_t": expected_calibration_error(
                                p_test, y[test], cfg["n_bins"]
                            ),
                            "ece_with_target_t": expected_calibration_error(
                                softmax(z[test], temps[tgt]), y[test], cfg["n_bins"]
                            ),
                        }
                    )
                    for score in ccfg["scores"]:
                        cal_s = SCORE_FUNCTIONS[score](p_cal)[np.arange(len(cal)), y[cal]]
                        for alpha in ccfg["alphas"]:
                            qhat = conformal_quantile(cal_s, alpha)
                            sets = prediction_sets(p_test, qhat, score)
                            rows.append(
                                {
                                    **d.ident(),
                                    "seed": seed,
                                    "source": src,
                                    "target": tgt,
                                    "score": score,
                                    "alpha": alpha,
                                    "n_cal": len(cal),
                                    "n_test": len(test),
                                    "qhat": qhat,
                                    "coverage": float(sets[np.arange(len(test)), y[test]].mean()),
                                    "mean_set_size": float(sets.sum(1).mean()),
                                }
                            )
        print(f"{m['short_name']}: done ({cfg['n_seeds']} seeds)")

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(tables / "shift_per_seed.csv", index=False)
    keys = ["model", "label", "prompt_format", "quantised", "source", "target", "score", "alpha"]
    agg = per_seed.groupby(keys, sort=False)[["coverage", "mean_set_size", "qhat", "n_cal"]].agg(
        ["mean", "std"]
    )
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    summary = agg.reset_index()
    # Coverage gap vs calibrating on the target category itself (the exchangeable control).
    ctrl = summary[summary["source"] == summary["target"]][
        ["model", "target", "score", "alpha", "coverage_mean", "mean_set_size_mean"]
    ].rename(columns={"coverage_mean": "coverage_in_dist", "mean_set_size_mean": "size_in_dist"})
    summary = summary.merge(ctrl, on=["model", "target", "score", "alpha"], how="left")
    summary.to_csv(tables / "shift_summary.csv", index=False)

    temp = pd.DataFrame(t_rows)
    tagg = temp.groupby(["model", "label", "prompt_format", "source", "target"], sort=False)[
        ["t_source", "t_target", "ece_with_source_t", "ece_with_target_t"]
    ].agg(["mean", "std"])
    tagg.columns = [f"{a}_{b}" for a, b in tagg.columns]
    tagg.reset_index().to_csv(tables / "shift_temperature.csv", index=False)

    main = summary[(summary["score"] == "lac") & (summary["alpha"] == ccfg["main_alpha"])]
    for fmt in main["prompt_format"].unique():
        fig = shift_coverage_grid(
            main[main["prompt_format"] == fmt], scfg["headline"], 1 - ccfg["main_alpha"]
        )
        fig.savefig(figures / f"shift_coverage_{fmt}.png")
        print(f"-> figures/shift_coverage_{fmt}.png")

    show = summary[
        summary.apply(lambda r: [r["source"], r["target"]] in scfg["headline"], axis=1)
        & (summary["prompt_format"] == "raw")
    ][
        [
            "model",
            "source",
            "target",
            "score",
            "alpha",
            "coverage_mean",
            "coverage_std",
            "coverage_in_dist",
            "mean_set_size_mean",
            "size_in_dist",
            "qhat_mean",
        ]
    ]
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
