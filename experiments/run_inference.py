"""Cache A/B/C/D logits over MMLU for one or more models. Resumable: finished subjects are skipped.

Usage:
    python experiments/run_inference.py --config configs/qwen2.5-0.5b.yaml
    python experiments/run_inference.py --config configs/qwen2.5-0.5b.yaml configs/qwen2.5-3b.yaml
    python experiments/run_inference.py --config configs/qwen2.5-0.5b.yaml --subjects marketing

Each finished subject is written atomically to cache/<short_name>/<split>/<subject>.parquet,
so an interrupted run (Ctrl+C, crash, sleep) resumes where it stopped. Every run appends
timing and peak GPU memory to _runs.jsonl in the same folder.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime, timezone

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


def run_config(cfg: InferenceConfig, subjects: list[str], overwrite: bool) -> None:
    """Run (or resume) inference for one config."""
    # Inference is a deterministic forward pass (no sampling); seeding is belt and braces.
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out_dir = cfg.output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in subjects if overwrite or not (out_dir / f"{s}.parquet").exists()]
    print(f"{cfg.short_name} / {cfg.split}: {len(subjects) - len(todo)} cached, {len(todo)} to do")
    if not todo:
        return

    df = load_mmlu(cfg.split)
    df = df[df["subject"].isin(todo)]

    torch.cuda.reset_peak_memory_stats()
    t_load = time.perf_counter()
    model, tok = load_model(cfg)
    load_seconds = time.perf_counter() - t_load
    letter_ids = answer_token_ids(tok, letter_prefix(cfg.prompt_format))

    # Never mix caches made with different settings in one folder.
    meta_path = out_dir / "_meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        keys = ("model_id", "prompt_format", "dtype", "load_in_4bit")
        same = (
            all(old["config"].get(k) == getattr(cfg, k) for k in keys)
            and old["prompt_version"] == PROMPT_VERSION
            and old["letter_token_ids"] == letter_ids
            and old["model_commit"] == model_commit(cfg)
        )
        if not same:
            raise SystemExit(f"{meta_path} was made with different settings; use a new cache_dir")
    else:
        write_metadata(cfg, model, letter_ids)

    t0 = time.perf_counter()
    with tqdm(total=len(df), unit="q", desc=cfg.short_name) as bar:
        for subject in todo:
            bar.set_postfix_str(subject)
            rows = run_subject(model, tok, df[df["subject"] == subject], cfg, letter_ids, bar)
            tmp = out_dir / f"{subject}.parquet.tmp"
            rows.to_parquet(tmp, index=False)
            os.replace(tmp, out_dir / f"{subject}.parquet")  # atomic: no half-written files
    seconds = time.perf_counter() - t0

    log = {
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "subjects": len(todo),
        "questions": len(df),
        "load_seconds": round(load_seconds, 1),
        "inference_seconds": round(seconds, 1),
        "questions_per_second": round(len(df) / seconds, 2),
        "peak_gpu_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "peak_gpu_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
    }
    with open(out_dir / "_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(log) + "\n")
    print(json.dumps(log))

    del model
    torch.cuda.empty_cache()


def main() -> None:
    """Parse arguments and run each config in turn."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True, nargs="+")
    ap.add_argument("--subjects", nargs="+", help="override the configs' subject list")
    ap.add_argument("--split", help="override the configs' split (test / validation / dev)")
    ap.add_argument("--overwrite", action="store_true", help="recompute subjects already cached")
    args = ap.parse_args()

    for path in args.config:
        cfg = InferenceConfig.from_yaml(path)
        if args.split:
            cfg.split = args.split
        subjects = args.subjects or cfg.subjects or list(SUBJECTS)
        unknown = set(subjects) - set(SUBJECTS)
        if unknown:
            raise SystemExit(f"unknown subjects: {sorted(unknown)}")
        run_config(cfg, subjects, args.overwrite)


if __name__ == "__main__":
    main()
