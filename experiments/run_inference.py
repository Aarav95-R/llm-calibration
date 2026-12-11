"""Cache A/B/C/D logits for one model over MMLU. Resumable: finished subjects are skipped.

Usage:
    python experiments/run_inference.py --config configs/qwen2.5-0.5b.yaml
    python experiments/run_inference.py --config configs/qwen2.5-0.5b.yaml --subjects marketing
"""

from __future__ import annotations

import argparse
import json
import os
import random

import torch
from tqdm import tqdm

from llm_calibration.data import SUBJECTS, load_mmlu
from llm_calibration.inference import (
    PROMPT_VERSION,
    InferenceConfig,
    answer_token_ids,
    letter_prefix,
    load_model,
    model_commit,
    run_subject,
    write_metadata,
)


def main() -> None:
    """Parse arguments and run (or resume) inference."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--subjects", nargs="+", help="override the config's subject list")
    ap.add_argument("--split", help="override the config's split (test / validation / dev)")
    ap.add_argument("--overwrite", action="store_true", help="recompute subjects already cached")
    args = ap.parse_args()

    cfg = InferenceConfig.from_yaml(args.config)
    if args.split:
        cfg.split = args.split
    subjects = args.subjects or cfg.subjects or list(SUBJECTS)
    unknown = set(subjects) - set(SUBJECTS)
    if unknown:
        raise SystemExit(f"unknown subjects: {sorted(unknown)}")

    # Inference is a deterministic forward pass (no sampling); seeding is belt and braces.
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out_dir = cfg.output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in subjects if args.overwrite or not (out_dir / f"{s}.parquet").exists()]
    print(f"{cfg.short_name} / {cfg.split}: {len(subjects) - len(todo)} cached, {len(todo)} to do")
    if not todo:
        return

    df = load_mmlu(cfg.split)
    df = df[df["subject"].isin(todo)]

    model, tok = load_model(cfg)
    letter_ids = answer_token_ids(tok, letter_prefix(cfg.prompt_format))

    # Never mix caches made with different settings in one folder.
    meta_path = out_dir / "_meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        same = (
            old["config"]["model_id"] == cfg.model_id
            and old["config"].get("prompt_format") == cfg.prompt_format
            and old["prompt_version"] == PROMPT_VERSION
            and old["letter_token_ids"] == letter_ids
            and old["model_commit"] == model_commit(cfg)
        )
        if not same:
            raise SystemExit(f"{meta_path} was made with different settings; use a new cache_dir")
    else:
        write_metadata(cfg, model, letter_ids)

    with tqdm(total=len(df), unit="q", desc=cfg.short_name) as bar:
        for subject in todo:
            bar.set_postfix_str(subject)
            rows = run_subject(model, tok, df[df["subject"] == subject], cfg, letter_ids, bar)
            tmp = out_dir / f"{subject}.parquet.tmp"
            rows.to_parquet(tmp, index=False)
            os.replace(tmp, out_dir / f"{subject}.parquet")  # atomic: no half-written files


if __name__ == "__main__":
    main()
