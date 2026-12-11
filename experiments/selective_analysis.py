"""Phase 6b: selective prediction: answer only when the conformal set has one answer.

Rule: build the LAC conformal set at level alpha; if it holds exactly one
option, answer with it, otherwise abstain. Sweeping alpha traces a curve of
*accuracy on answered questions* against *share of questions answered*.

Baseline: answer when the top-answer confidence is at least a threshold,
sweeping the threshold over all values (the standard risk-coverage curve).

Why compare the two? For LAC, option k is in the set iff p_k >= tau with
tau = 1 - q̂. So the set has exactly one answer iff p_top >= tau > p_second. On
MMLU q̂ is large (0.76-0.94), so tau is below 0.25 and the top option (always
>= 0.25 with four options) clears it automatically: the singleton rule is then
"answer iff the *runner-up* probability is below tau". That ranks questions by
the second-best option, not by confidence, so the two curves need not agree.
We check the runner-up equivalence on the data rather than assume it.

Same splits as Phases 4-5: T on fit_t, q̂ on cal, everything measured on test.

Outputs (results/):
    tables/selective_per_seed.csv     model x alpha x seed (conformal rule)
    tables/selective_summary.csv      mean/std over seeds
    tables/selective_baseline_curve.csv  confidence-threshold curve, mean over seeds
    figures/selective_<fmt>.png

Usage:
    python experiments/selective_analysis.py --config configs/analysis.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_calibration.analysis import load_analysis_config, load_model_data
from llm_calibration.conformal import SCORE_FUNCTIONS, conformal_quantile, prediction_sets
from llm_calibration.metrics import fit_temperature, softmax
from llm_calibration.plots import selective_grid
from llm_calibration.splits import three_way_split

RATE_GRID = np.linspace(0.01, 1.0, 100)


def confidence_curve(conf: np.ndarray, correct: np.ndarray) -> np.ndarray:
    """Accuracy on the most-confident ``r`` share of questions, for r in ``RATE_GRID``."""
    order = np.argsort(-conf, kind="stable")
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    k = np.maximum(np.ceil(RATE_GRID * len(order)).astype(int), 1)
    return cum_acc[k - 1]


def main() -> None:
    """Run the selective-prediction analysis for every model in the config."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/analysis.yaml")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    cfg = load_analysis_config(args.config)
    sel = cfg["selective"]
    tables = Path(args.results_dir) / "tables"
    figures = Path(args.results_dir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    score = sel["score"]

    rows, curves = [], []
    for m in cfg["models"]:
        d = load_model_data(cfg["cache_dir"], m["short_name"], m["label"], cfg["split"])
        z, y = d.logits, d.labels
        n = len(y)
        for seed in range(cfg["n_seeds"]):
            sp = three_way_split(n, seed, tuple(cfg["fractions"]))
            cal, test = sp["cal"], sp["test"]
            t = fit_temperature(z[sp["fit_t"]], y[sp["fit_t"]])
            p_cal, p_test = softmax(z[cal], t), softmax(z[test], t)
            cal_s = SCORE_FUNCTIONS[score](p_cal)[np.arange(len(cal)), y[cal]]
            conf = p_test.max(1)
            correct = p_test.argmax(1) == y[test]
            curves.append(
                pd.DataFrame(
                    {
                        **d.ident(),
                        "seed": seed,
                        "answer_rate": RATE_GRID,
                        "accuracy": confidence_curve(conf, correct),
                    }
                )
            )
            for alpha in sel["alphas"]:
                qhat = conformal_quantile(cal_s, alpha)
                sets = prediction_sets(p_test, qhat, score)
                answered = sets.sum(1) == 1
                # The singleton is always the top option for LAC; check it.
                top_in = sets[np.arange(len(test)), p_test.argmax(1)]
                assert np.all(top_in[answered])
                rate = float(answered.mean())
                # Baseline at the same answer rate: the most confident `rate` share.
                k = int(answered.sum())
                base_acc = (
                    float(correct[np.argsort(-conf, kind="stable")[:k]].mean()) if k else np.nan
                )
                rows.append(
                    {
                        **d.ident(),
                        "score": score,
                        "alpha": alpha,
                        "seed": seed,
                        "qhat": qhat,
                        "answer_rate": rate,
                        "accuracy": float(correct[answered].mean()) if k else np.nan,
                        "baseline_accuracy_same_rate": base_acc,
                        "full_accuracy": float(correct.mean()),
                        "coverage": float(sets[np.arange(len(test)), y[test]].mean()),
                        # Share of test questions where "set has one answer" agrees with
                        # "runner-up probability < 1 - qhat" (exact whenever 1 - qhat <= 1/K).
                        "agrees_with_runner_up_rule": float(
                            np.mean(answered == (np.sort(p_test, 1)[:, -2] < 1 - qhat))
                        ),
                    }
                )
        print(f"{m['short_name']}: done ({cfg['n_seeds']} seeds)")

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(tables / "selective_per_seed.csv", index=False)
    keys = ["model", "label", "prompt_format", "quantised", "score", "alpha"]
    cols = [
        "qhat",
        "answer_rate",
        "accuracy",
        "baseline_accuracy_same_rate",
        "full_accuracy",
        "coverage",
        "agrees_with_runner_up_rule",
    ]
    agg = per_seed.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    summary = agg.reset_index()
    summary.to_csv(tables / "selective_summary.csv", index=False)

    curve = (
        pd.concat(curves)
        .groupby(["model", "label", "prompt_format", "answer_rate"], sort=False)["accuracy"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "accuracy", "std": "accuracy_std"})
    )
    curve.to_csv(tables / "selective_baseline_curve.csv", index=False)

    for fmt in summary["prompt_format"].unique():
        s = summary[summary["prompt_format"] == fmt]
        panels = []
        for mod in dict.fromkeys(s["model"]):
            pts = s[s["model"] == mod].rename(
                columns={"answer_rate_mean": "answer_rate", "accuracy_mean": "accuracy"}
            )
            panels.append(
                (
                    pts["label"].iloc[0],
                    curve[curve["model"] == mod],
                    pts,
                    float(pts["full_accuracy_mean"].iloc[0]),
                )
            )
        selective_grid(panels).savefig(figures / f"selective_{fmt}.png")
        print(f"-> figures/selective_{fmt}.png")

    show = summary[summary["alpha"].isin(sel["table_alphas"])][
        [
            "model",
            "alpha",
            "qhat_mean",
            "answer_rate_mean",
            "answer_rate_std",
            "accuracy_mean",
            "accuracy_std",
            "baseline_accuracy_same_rate_mean",
            "full_accuracy_mean",
            "agrees_with_runner_up_rule_mean",
        ]
    ]
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
