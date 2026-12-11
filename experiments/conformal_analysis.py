"""Phase 5: split conformal prediction sets: coverage, set size, per-subject breakdown.

For every cached model and each of ``n_seeds`` random three-way splits:

1. Fit temperature T on ``fit_t`` (only used for the ``ts`` probability variant).
2. Compute the conformal threshold on ``cal`` for each score (LAC, APS) and each
   alpha (0.2 / 0.1 / 0.05).
3. Build prediction sets on ``test``; record coverage and the set-size distribution.

Coverage is compared with theory (``conformal.coverage_theory``): mean
``k/(n+1)`` and the split-to-split spread expected from the Beta + binomial noise.

For ``main_alpha`` / ``main_probs`` each test question's outcome is also stored, so
coverage and set size can be broken down by MMLU subject and category, pooling
over the seeds in which the question landed in the test split.

Outputs (results/):
    tables/conformal_per_seed.csv        model x probs x score x alpha x seed
    tables/conformal_summary.csv         mean/std over seeds + theory
    tables/conformal_by_subject.csv      per subject (main alpha, main probs)
    tables/conformal_by_category.csv     per MMLU category (same)
    figures/conformal_subject_coverage_<fmt>.png
    figures/conformal_set_sizes_<fmt>.png

Usage:
    python experiments/conformal_analysis.py --config configs/analysis.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_calibration.analysis import load_analysis_config, load_model_data
from llm_calibration.conformal import (
    SCORE_FUNCTIONS,
    conformal_quantile,
    coverage_theory,
    prediction_sets,
)
from llm_calibration.metrics import fit_temperature, softmax
from llm_calibration.plots import set_size_grid, subject_coverage_grid
from llm_calibration.splits import three_way_split


def main() -> None:
    """Run the conformal analysis for every model in the config."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/analysis.yaml")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    cfg = load_analysis_config(args.config)
    ccfg = cfg["conformal"]
    tables = Path(args.results_dir) / "tables"
    figures = Path(args.results_dir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    main_alpha, main_probs = ccfg["main_alpha"], ccfg["main_probs"]

    rows, subj_rows = [], []
    for m in cfg["models"]:
        d = load_model_data(cfg["cache_dir"], m["short_name"], m["label"], cfg["split"])
        z, y = d.logits, d.labels
        n = len(y)
        correct_top1 = z.argmax(1) == y
        # Per-question accumulators for the subject breakdown (main alpha / probs).
        acc_cov = {s: np.zeros(n) for s in ccfg["scores"]}
        acc_size = {s: np.zeros(n) for s in ccfg["scores"]}
        n_in_test = np.zeros(n)

        for seed in range(cfg["n_seeds"]):
            sp = three_way_split(n, seed, tuple(cfg["fractions"]))
            cal, test = sp["cal"], sp["test"]
            t = fit_temperature(z[sp["fit_t"]], y[sp["fit_t"]])
            n_in_test[test] += 1
            for probs_name in ccfg["probs"]:
                temp = t if probs_name == "ts" else 1.0
                p_cal, p_test = softmax(z[cal], temp), softmax(z[test], temp)
                for score in ccfg["scores"]:
                    cal_s = SCORE_FUNCTIONS[score](p_cal)[np.arange(len(cal)), y[cal]]
                    for alpha in ccfg["alphas"]:
                        qhat = conformal_quantile(cal_s, alpha)
                        sets = prediction_sets(p_test, qhat, score)
                        covered = sets[np.arange(len(test)), y[test]]
                        sizes = sets.sum(1)
                        rows.append(
                            {
                                **d.ident(),
                                "probs": probs_name,
                                "score": score,
                                "alpha": alpha,
                                "seed": seed,
                                "temperature": temp,
                                "n_cal": len(cal),
                                "n_test": len(test),
                                "qhat": qhat,
                                "coverage": float(covered.mean()),
                                "mean_set_size": float(sizes.mean()),
                                **{f"frac_size_{k}": float((sizes == k).mean()) for k in range(5)},
                                # Accuracy when the set is a single answer.
                                "singleton_accuracy": float(covered[sizes == 1].mean())
                                if (sizes == 1).any()
                                else np.nan,
                            }
                        )
                        if alpha == main_alpha and probs_name == main_probs:
                            acc_cov[score][test] += covered
                            acc_size[score][test] += sizes
        print(f"{m['short_name']}: done ({cfg['n_seeds']} seeds)")

        # Per-subject: pool every (question, seed) pair where the question was in test.
        q = pd.DataFrame(
            {
                "subject": d.subject,
                "category": d.category,
                "correct": correct_top1,
                "n_in_test": n_in_test,
            }
        )
        for score in ccfg["scores"]:
            q["cov_sum"], q["size_sum"] = acc_cov[score], acc_size[score]
            g = q.groupby(["subject", "category"])
            sub = g.agg(
                n_questions=("correct", "size"),
                subject_accuracy=("correct", "mean"),
                cov_sum=("cov_sum", "sum"),
                size_sum=("size_sum", "sum"),
                n_obs=("n_in_test", "sum"),
            ).reset_index()
            sub["coverage"] = sub["cov_sum"] / sub["n_obs"]
            sub["mean_set_size"] = sub["size_sum"] / sub["n_obs"]
            # Standard error from the number of distinct questions (seeds re-use them).
            sub["coverage_se"] = np.sqrt(
                sub["coverage"] * (1 - sub["coverage"]) / sub["n_questions"]
            )
            for k, v in d.ident().items():
                sub[k] = v
            sub["score"], sub["alpha"], sub["probs"] = score, main_alpha, main_probs
            subj_rows.append(sub.drop(columns=["cov_sum", "size_sum"]))

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(tables / "conformal_per_seed.csv", index=False)

    keys = ["model", "label", "prompt_format", "quantised", "probs", "score", "alpha"]
    cols = [
        "coverage",
        "mean_set_size",
        *[f"frac_size_{k}" for k in range(5)],
        "singleton_accuracy",
        "qhat",
    ]
    agg = per_seed.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    summary = agg.reset_index()
    n_cal, n_test = int(per_seed["n_cal"].iloc[0]), int(per_seed["n_test"].iloc[0])
    theory = summary["alpha"].map(lambda a: coverage_theory(n_cal, n_test, a))
    summary["theory_coverage_mean"] = [t[0] for t in theory]
    summary["theory_coverage_std"] = [t[1] for t in theory]
    summary.to_csv(tables / "conformal_summary.csv", index=False)

    by_subject = pd.concat(subj_rows, ignore_index=True)
    by_subject.to_csv(tables / "conformal_by_subject.csv", index=False)
    by_cat = (
        by_subject.assign(
            cov_n=by_subject["coverage"] * by_subject["n_obs"],
            size_n=by_subject["mean_set_size"] * by_subject["n_obs"],
            acc_n=by_subject["subject_accuracy"] * by_subject["n_questions"],
        )
        .groupby(["model", "label", "prompt_format", "score", "category"], sort=False)
        .agg(
            n_questions=("n_questions", "sum"),
            n_obs=("n_obs", "sum"),
            cov_n=("cov_n", "sum"),
            size_n=("size_n", "sum"),
            acc_n=("acc_n", "sum"),
        )
        .reset_index()
    )
    by_cat["accuracy"] = by_cat["acc_n"] / by_cat["n_questions"]
    by_cat["coverage"] = by_cat["cov_n"] / by_cat["n_obs"]
    by_cat["mean_set_size"] = by_cat["size_n"] / by_cat["n_obs"]
    by_cat.drop(columns=["cov_n", "size_n", "acc_n"]).to_csv(
        tables / "conformal_by_category.csv", index=False
    )

    # Figures: one set per prompt format, models in config order.
    score_label = {"lac": "LAC", "aps": "APS"}
    main = summary[(summary["alpha"] == main_alpha) & (summary["probs"] == main_probs)]
    for fmt in main["prompt_format"].unique():
        labels = main[main["prompt_format"] == fmt].drop_duplicates("model")
        panels = [
            (
                lab,
                by_subject[(by_subject["model"] == mod) & (by_subject["score"] == sc)],
            )
            for sc in ccfg["scores"]
            for mod, lab in zip(labels["model"], labels["label"], strict=True)
        ]
        fig = subject_coverage_grid(
            panels, 1 - main_alpha, [score_label[s] for s in ccfg["scores"]]
        )
        fig.savefig(figures / f"conformal_subject_coverage_{fmt}.png")
        size_panels = []
        for mod, lab in zip(labels["model"], labels["label"], strict=True):
            r = main[main["model"] == mod].set_index("score")
            size_panels.append(
                (
                    lab,
                    {
                        score_label[sc]: r.loc[
                            sc, [f"frac_size_{k}_mean" for k in range(5)]
                        ].to_numpy(dtype=float)
                        for sc in ccfg["scores"]
                    },
                )
            )
        set_size_grid(size_panels).savefig(figures / f"conformal_set_sizes_{fmt}.png")
        print(f"-> figures for {fmt}")

    show = summary[summary["probs"] == main_probs][
        [
            "model",
            "score",
            "alpha",
            "coverage_mean",
            "coverage_std",
            "theory_coverage_mean",
            "theory_coverage_std",
            "mean_set_size_mean",
            "frac_size_1_mean",
            "frac_size_0_mean",
        ]
    ]
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
