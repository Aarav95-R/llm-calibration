"""One row per cached model: coverage of the data, accuracy, letter mass, run cost.

Writes results/tables/inference_summary.csv. This is a sanity table for the cache,
not a results table: calibration analysis comes in later phases.

Usage:
    python experiments/summarize_inference.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from llm_calibration.data import LETTERS, SUBJECTS
from llm_calibration.inference import letter_logits, letter_mass, load_cache

EXPECTED_TEST_QUESTIONS = 14042


def main() -> None:
    """Summarise every model folder under the cache directory."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/tables/inference_summary.csv")
    args = ap.parse_args()

    rows = []
    for folder in sorted(Path(args.cache_dir).iterdir()):
        split_dir = folder / args.split
        if not (split_dir / "_meta.json").exists():
            continue
        meta = json.loads((split_dir / "_meta.json").read_text(encoding="utf-8"))
        df = load_cache(args.cache_dir, folder.name, args.split)
        mass = letter_mass(df)
        pred = letter_logits(df).argmax(1)
        runs_file = split_dir / "_runs.jsonl"
        runs = (
            [json.loads(x) for x in runs_file.read_text().splitlines()]
            if runs_file.exists()
            else []
        )
        rows.append(
            {
                "short_name": folder.name,
                "model_id": meta["config"]["model_id"],
                "prompt_format": meta["config"]["prompt_format"],
                "load_in_4bit": meta["config"]["load_in_4bit"],
                "model_commit": meta["model_commit"],
                "n_questions": len(df),
                "n_subjects": df["subject"].nunique(),
                "complete": len(df) == EXPECTED_TEST_QUESTIONS
                and df["subject"].nunique() == len(SUBJECTS)
                and df["question_id"].is_unique,
                "accuracy": float((pred == df["answer"].to_numpy()).mean()),
                "letter_mass_mean": float(mass.mean()),
                "letter_mass_min": float(mass.min()),
                "frac_top_token_is_letter": float(df["top_token"].str.strip().isin(LETTERS).mean()),
                "any_nonfinite_logit": bool(not np.isfinite(letter_logits(df)).all()),
                "inference_minutes": round(sum(r["inference_seconds"] for r in runs) / 60, 1),
                "peak_gpu_reserved_gb": max(
                    (r["peak_gpu_reserved_gb"] for r in runs), default=None
                ),
            }
        )
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.drop(columns=["model_id", "model_commit"]).round(4).to_string(index=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
