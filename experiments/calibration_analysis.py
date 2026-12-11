"""Phase 4: calibration of each model, before and after temperature scaling.

For every cached model and each of ``n_seeds`` random splits:

1. Fit one temperature T on the ``fit_t`` part (minimise NLL).
2. On the ``test`` part, compute accuracy, ECE (equal-width and equal-mass),
   Brier, NLL and mean confidence, before (T = 1) and after (fitted T).
3. Repeat (2) separately for questions where the model put >= ``mass_threshold``
   of its next-token probability on A-D and for the rest, to see whether the
   "wanted to say something else" questions behave differently.

Outputs (results/):
    tables/calibration_per_seed.csv     one row per model x seed x stage
    tables/calibration_summary.csv      mean and std over seeds
    tables/calibration_by_letter_mass.csv  mass-stratified check, mean/std over seeds
    figures/reliability_<prompt_format>.png  reliability diagrams, one split

Usage:
    python experiments/calibration_analysis.py --config configs/analysis.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from llm_calibration.inference import letter_logits, letter_mass, load_cache
from llm_calibration.metrics import (
    calibration_summary,
    ece_noise_floor,
    expected_calibration_error,
    fit_temperature,
    softmax,
)
from llm_calibration.plots import BLUE, ORANGE, ReliabilitySeries, reliability_grid
from llm_calibration.splits import three_way_split

METRICS = [
    "accuracy",
    "mean_confidence",
    "overconfidence",
    "ece",
    "ece_noise_floor",
    "ece_equal_mass",
    "brier",
    "nll",
]


def summarize(
    probs: np.ndarray, labels: np.ndarray, n_bins: int, rng: np.random.Generator
) -> dict[str, float]:
    """Headline metrics plus mean confidence, its gap to accuracy, and the ECE noise floor."""
    out = calibration_summary(probs, labels, n_bins)
    out["mean_confidence"] = float(probs.max(axis=1).mean())
    # > 0: the model claims more confidence than its accuracy earns.
    out["overconfidence"] = out["mean_confidence"] - out["accuracy"]
    out["ece_noise_floor"] = ece_noise_floor(probs, n_bins, rng)
    return out


def load_model_data(cache_dir: str, short_name: str, split: str) -> dict[str, Any]:
    """Logits, labels, letter mass and prompt format for one cached model."""
    df = load_cache(cache_dir, short_name, split)
    meta = json.loads((Path(cache_dir) / short_name / split / "_meta.json").read_text("utf-8"))
    return {
        "logits": letter_logits(df),
        "labels": df["answer"].to_numpy(dtype=np.int64),
        "mass": letter_mass(df),
        "prompt_format": meta["config"]["prompt_format"],
        "quantised": bool(meta["config"]["load_in_4bit"]),
    }


def main() -> None:
    """Run the calibration analysis for every model in the config."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/analysis.yaml")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tables = Path(args.results_dir) / "tables"
    figures = Path(args.results_dir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    n_bins, thr = cfg["n_bins"], cfg["mass_threshold"]

    rows, mass_rows, panels = [], [], {}
    for m in cfg["models"]:
        d = load_model_data(cfg["cache_dir"], m["short_name"], cfg["split"])
        z, y, mass = d["logits"], d["labels"], d["mass"]
        n = len(y)
        ident = {
            "model": m["short_name"],
            "label": m["label"],
            "prompt_format": d["prompt_format"],
            "quantised": d["quantised"],
        }
        for seed in range(cfg["n_seeds"]):
            s = three_way_split(n, seed, tuple(cfg["fractions"]))
            t = fit_temperature(z[s["fit_t"]], y[s["fit_t"]])
            test = s["test"]
            for stage, temp in (("before", 1.0), ("after", t)):
                p = softmax(z[test], temp)
                rows.append(
                    {
                        **ident,
                        "seed": seed,
                        "stage": stage,
                        "temperature": temp,
                        "n_fit_t": len(s["fit_t"]),
                        "n_test": len(test),
                        **summarize(p, y[test], n_bins, np.random.default_rng(seed)),
                    }
                )
                high = mass[test] >= thr
                for group, mask in (("high", high), ("low", ~high)):
                    if mask.sum() == 0:
                        continue
                    pg, yg = p[mask], y[test][mask]
                    mass_rows.append(
                        {
                            **ident,
                            "seed": seed,
                            "stage": stage,
                            "mass_group": group,
                            "n": int(mask.sum()),
                            "frac_of_test": float(mask.mean()),
                            "accuracy": float((pg.argmax(1) == yg).mean()),
                            "mean_confidence": float(pg.max(1).mean()),
                            "ece": expected_calibration_error(pg, yg, n_bins),
                        }
                    )
            if seed == cfg["figure_seed"]:
                panels.setdefault(d["prompt_format"], []).append(
                    (
                        f"{m['label']}  (T = {t:.2f})",
                        [
                            ReliabilitySeries("before (T = 1)", softmax(z[test]), BLUE, "o", "-"),
                            ReliabilitySeries(
                                "after temperature scaling", softmax(z[test], t), ORANGE, "s", "--"
                            ),
                        ],
                        y[test],
                    )
                )
        print(f"{m['short_name']}: done ({cfg['n_seeds']} seeds)")

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(tables / "calibration_per_seed.csv", index=False)

    keys = ["model", "label", "prompt_format", "quantised", "stage"]
    agg = per_seed.groupby(keys, sort=False)[["temperature", *METRICS]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    summary = agg.reset_index()
    summary.to_csv(tables / "calibration_summary.csv", index=False)

    by_mass = pd.DataFrame(mass_rows)
    magg = by_mass.groupby([*keys, "mass_group"], sort=False)[
        ["n", "frac_of_test", "accuracy", "mean_confidence", "ece"]
    ].agg(["mean", "std"])
    magg.columns = [f"{a}_{b}" for a, b in magg.columns]
    magg.reset_index().to_csv(tables / "calibration_by_letter_mass.csv", index=False)

    for fmt, pan in panels.items():
        fig = reliability_grid(pan, n_bins=n_bins)
        out = figures / f"reliability_{fmt}.png"
        fig.savefig(out)
        print(f"-> {out}")

    show = summary[
        keys[:1]
        + [
            "stage",
            "temperature_mean",
            "accuracy_mean",
            "mean_confidence_mean",
            "ece_mean",
            "ece_std",
            "ece_noise_floor_mean",
            "ece_equal_mass_mean",
            "brier_mean",
            "nll_mean",
        ]
    ]
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(show.round(4).to_string(index=False))
    print(
        f"-> {tables}/calibration_summary.csv, calibration_per_seed.csv, "
        "calibration_by_letter_mass.csv"
    )


if __name__ == "__main__":
    main()
