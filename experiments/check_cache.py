"""Sanity-check a model's cached logits: accuracy, letter mass, format failures.

Usage:
    python experiments/check_cache.py --model qwen2.5-0.5b [--split test]
"""

from __future__ import annotations

import argparse

import numpy as np

from llm_calibration.data import LETTERS
from llm_calibration.inference import letter_logits, letter_mass, load_cache
from llm_calibration.metrics import calibration_summary, softmax


def main() -> None:
    """Print a per-subject and overall summary of one model's cache."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="short_name used in the config")
    ap.add_argument("--split", default="test")
    ap.add_argument("--cache-dir", default="cache")
    args = ap.parse_args()

    df = load_cache(args.cache_dir, args.model, args.split)
    probs = softmax(letter_logits(df))
    y = df["answer"].to_numpy()
    df["correct"] = probs.argmax(1) == y
    df["mass"] = letter_mass(df)
    df["top_is_letter"] = df["top_token"].str.strip().isin(LETTERS)

    per_subject = df.groupby("subject").agg(
        n=("correct", "size"), accuracy=("correct", "mean"), mean_mass=("mass", "mean")
    )
    print(per_subject.round(3).to_string())
    print()
    print(f"questions: {len(df)}  subjects: {df['subject'].nunique()}")
    for k, v in calibration_summary(probs, y).items():
        print(f"{k:>15}: {v:.4f}")
    print(f"{'letter mass':>15}: mean {df['mass'].mean():.4f}, min {df['mass'].min():.4f}")
    print(f"{'top tok letter':>15}: {df['top_is_letter'].mean():.4f}")
    print(f"answer distribution (truth): {np.bincount(y, minlength=4) / len(y)}")
    print(f"answer distribution (pred):  {np.bincount(probs.argmax(1), minlength=4) / len(y)}")
    others = df.loc[~df["top_is_letter"], "top_token"].value_counts().head(10)
    if len(others):
        print("most common non-letter top tokens:")
        print(others.to_string())


if __name__ == "__main__":
    main()
