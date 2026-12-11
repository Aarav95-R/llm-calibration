"""Look at what the model actually sees and wants to say before trusting cached logits.

Prints the full rendered prompt for one question, the token ids of "A" vs " A",
the top-10 next tokens for a few questions, how much probability lands on each
letter variant, and whether batching changes the letter logits.

Usage:
    python experiments/inspect_prompt.py --config configs/qwen2.5-0.5b.yaml --subject marketing
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from llm_calibration.data import LETTERS, load_mmlu
from llm_calibration.inference import (
    InferenceConfig,
    answer_token_ids,
    build_prompt,
    letter_prefix,
    load_model,
    score_batch,
)


def main() -> None:
    """Run the inspection."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--subject", default="marketing")
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    cfg = InferenceConfig.from_yaml(args.config)
    df = load_mmlu(cfg.split)
    df = df[df["subject"] == args.subject].head(args.n)
    model, tok = load_model(cfg)

    prompts = [
        build_prompt(tok, r.subject, r.question, r.choices, cfg.prompt_format)
        for r in df.itertuples()
    ]
    print("=== Rendered prompt (question 1) ===")
    print(prompts[0])
    print("=== end ===\n")

    variants = {"no space": "", "leading space": " "}
    ids = {name: answer_token_ids(tok, p) for name, p in variants.items()}
    for name, v in ids.items():
        print(f"letter token ids ({name}): {dict(zip(LETTERS, v, strict=True))}")
    print()

    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    with torch.inference_mode():
        h = model.get_decoder()(**enc, position_ids=pos).last_hidden_state[:, -1, :]
        probs = torch.softmax(model.get_output_embeddings()(h).float(), dim=-1).cpu().numpy()

    for i, r in enumerate(df.itertuples()):
        top = np.argsort(-probs[i])[:10]
        shown = ", ".join(f"{tok.decode([t])!r}:{probs[i, t]:.3f}" for t in top)
        mass = {name: probs[i, v].sum() for name, v in ids.items()}
        print(
            f"q{i} answer={LETTERS[r.answer]} | mass no-space={mass['no space']:.3f} "
            f"space={mass['leading space']:.3f}\n   top-10: {shown}"
        )

    letter_ids = answer_token_ids(tok, letter_prefix(cfg.prompt_format))
    batched = score_batch(model, tok, prompts, letter_ids)["letter_logits"]
    single = np.vstack([score_batch(model, tok, [p], letter_ids)["letter_logits"] for p in prompts])
    diff = np.abs(batched - single).max()
    print(f"\nbatched vs one-at-a-time letter logits: max |diff| = {diff:.4f}")
    print(f"(typical logit magnitude: {np.abs(single).mean():.2f})")


if __name__ == "__main__":
    main()
