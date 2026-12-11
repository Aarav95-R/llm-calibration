"""Diagnostics behind two design decisions. Runs on the VALIDATION split only.

1. Prompt format: how much next-token probability lands on the answer letters,
   and the resulting accuracy / calibration, for each prompt format. Choosing the
   prompt on validation data keeps the test split untouched.
2. Numerics: how much bfloat16 and batching perturb the 4-way probabilities,
   compared with a float32, one-question-at-a-time reference.

Writes results/tables/prompt_formats_<model>.csv and numerics_bf16_<model>.csv.

Usage:
    python experiments/diagnose_prompt_and_numerics.py --config configs/qwen2.5-0.5b.yaml
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from llm_calibration.data import load_mmlu
from llm_calibration.inference import (
    PROMPT_FORMATS,
    InferenceConfig,
    answer_token_ids,
    build_prompt,
    letter_prefix,
    load_model,
    make_batches,
    score_batch,
)
from llm_calibration.metrics import calibration_summary, softmax


def score_all(model, tok, prompts, ids, budget, single=False):
    """Letter logits and full-vocab log-normaliser for all prompts."""
    n = len(prompts)
    logits, lse = np.zeros((n, 4)), np.zeros(n)
    lengths = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
    batches = [[i] for i in range(n)] if single else make_batches(lengths, budget)
    for b in batches:
        out = score_batch(model, tok, [prompts[i] for i in b], ids)
        logits[b], lse[b] = out["letter_logits"], out["logsumexp_full"]
    return logits, lse


def prompts_for(tok, df, fmt):
    """Render every row of ``df`` in prompt format ``fmt``."""
    return [
        build_prompt(tok, r.subject, r.question, r.choices, fmt) for r in df.itertuples(index=False)
    ]


def main() -> None:
    """Run both diagnostics, print and save tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-numerics", type=int, default=200)
    ap.add_argument(
        "--skip-numerics",
        action="store_true",
        help="skip the fp32 comparison (needed for models whose fp32 copy won't fit)",
    )
    ap.add_argument("--out-dir", default="results/tables")
    args = ap.parse_args()
    cfg = InferenceConfig.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_mmlu("validation")
    y = df["answer"].to_numpy()
    model, tok = load_model(cfg)

    rows = []
    for fmt in PROMPT_FORMATS:
        ids = answer_token_ids(tok, letter_prefix(fmt))
        logits, lse = score_all(model, tok, prompts_for(tok, df, fmt), ids, cfg.max_batch_tokens)
        mass = np.exp(logits - lse[:, None]).sum(1)
        rows.append(
            {
                "model": cfg.model_id,
                "split": "validation",
                "n": len(df),
                "prompt_format": fmt,
                "letter_mass_mean": mass.mean(),
                "frac_letter_mass_below_0.5": (mass < 0.5).mean(),
                **calibration_summary(softmax(logits), y),
            }
        )
    fmt_table = pd.DataFrame(rows)
    fmt_path = out_dir / f"prompt_formats_{cfg.short_name}.csv"
    fmt_table.to_csv(fmt_path, index=False)
    print(fmt_table.drop(columns=["model", "split"]).round(4).to_string(index=False))
    print(f"-> {fmt_path}\n")

    if args.skip_numerics:
        return

    # Numerics, using the config's own prompt format.
    sub = df.sample(n=args.n_numerics, random_state=0)
    prompts = prompts_for(tok, sub, cfg.prompt_format)
    ids = answer_token_ids(tok, letter_prefix(cfg.prompt_format))
    runs = {
        "bf16_batched": score_all(model, tok, prompts, ids, cfg.max_batch_tokens)[0],
        "bf16_single": score_all(model, tok, prompts, ids, 0, single=True)[0],
    }
    del model
    torch.cuda.empty_cache()
    model32, _ = load_model(replace(cfg, dtype="float32"))
    ref = score_all(model32, tok, prompts, ids, 0, single=True)[0]
    runs["fp32_batched"] = score_all(model32, tok, prompts, ids, cfg.max_batch_tokens)[0]
    p_ref = softmax(ref)
    num_rows = []
    for name, z in runs.items():
        dp = np.abs(softmax(z) - p_ref)
        num_rows.append(
            {
                "model": cfg.model_id,
                "prompt_format": cfg.prompt_format,
                "n": len(sub),
                "run": name,
                "reference": "fp32_single",
                "max_abs_dprob": dp.max(),
                "mean_abs_dprob": dp.mean(),
                "argmax_agreement": (z.argmax(1) == ref.argmax(1)).mean(),
            }
        )
    num_table = pd.DataFrame(num_rows)
    num_path = out_dir / f"numerics_bf16_{cfg.short_name}.csv"
    num_table.to_csv(num_path, index=False)
    print(num_table.drop(columns=["model"]).round(4).to_string(index=False))
    print(f"-> {num_path}")


if __name__ == "__main__":
    main()
