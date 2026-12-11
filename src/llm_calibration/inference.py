"""Run a causal LM over MMLU once and cache the four answer-letter logits.

What we store per question (one parquet file per subject):

* ``logit_A â€¦ logit_D`` â€” the model's raw next-token scores for the four letters,
  computed in float32. Everything later (softmax, temperature, conformal) is
  derived from these, so the GPU is never needed again.
* ``logsumexp_full`` â€” log of the softmax normaliser over the *whole* vocabulary
  (~150k tokens). ``exp(logit_A âˆ’ logsumexp_full)`` is the probability the model
  puts on "A" among everything it could say; summing over Aâ€“D gives the
  *letter mass*. A low letter mass means the model wanted to say something else
  (e.g. "The"), and the 4-way softmax would hide that.
* ``top_token_id`` â€” the single most likely next token over the full vocabulary.

Torch / transformers are imported lazily so the analysis code and the tests run
without them.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import yaml

from llm_calibration.data import LETTERS, format_question

if TYPE_CHECKING:  # pragma: no cover
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

PROMPT_VERSION = "mmlu-zero-shot-v2"

PromptFormat = Literal["raw", "chat", "chat_instruction", "chat_prefill"]
PROMPT_FORMATS: tuple[str, ...] = ("raw", "chat", "chat_instruction", "chat_prefill")
INSTRUCTION = "Answer with only the letter (A, B, C, or D) of the correct option."
PREFILL = "The answer is"


@dataclass
class InferenceConfig:
    """Settings for one inference run (loaded from a YAML file in configs/)."""

    model_id: str
    short_name: str
    revision: str | None = None
    dtype: str = "bfloat16"
    load_in_4bit: bool = False
    prompt_format: PromptFormat = "raw"
    max_batch_tokens: int = 16384
    max_length: int = 4096
    split: str = "test"
    subjects: list[str] | None = None  # None = all 57
    cache_dir: str = "cache"
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str]) -> InferenceConfig:
        """Load a config, rejecting unknown keys (typos should fail loudly)."""
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        known = set(cls.__dataclass_fields__)
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
        cfg = cls(**raw)
        if cfg.prompt_format not in PROMPT_FORMATS:
            raise ValueError(f"prompt_format must be one of {PROMPT_FORMATS}")
        return cfg

    def output_dir(self) -> Path:
        """Folder holding this model's cached logits for this split."""
        return Path(self.cache_dir) / self.short_name / self.split


def load_model(cfg: InferenceConfig) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load model + tokenizer onto the GPU in eval mode."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.revision)
    tok.padding_side = "left"  # so the last position of every row is a real token
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs: dict[str, Any] = {
        "revision": cfg.revision,
        "device_map": "cuda",
        # Recent transformers fetch and run optimised "hub kernels" by default.
        # Disable: they are third-party code downloaded at load time, need
        # triton (unavailable on Windows) and would change the numerics.
        "use_kernels": False,
    }
    if cfg.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kwargs["dtype"] = getattr(torch, cfg.dtype)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **kwargs)
    model.eval()
    return model, tok


def answer_token_ids(tok: PreTrainedTokenizerBase, prefix: str = "") -> list[int]:
    """Token ids of the four answer letters; each must be exactly one token."""
    ids = []
    for letter in LETTERS:
        enc = tok.encode(prefix + letter, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"{prefix + letter!r} is not a single token: {enc}")
        ids.append(enc[0])
    if len(set(ids)) != len(ids):
        raise ValueError(f"answer letters map to duplicate token ids: {ids}")
    return ids


def letter_prefix(prompt_format: str) -> str:
    """Whether the answer letter follows a space.

    After ``Answer:`` or ``The answer is`` the natural next token is `` A`` (with a
    leading space); at the start of an assistant reply it is ``A``. These are
    different token ids, so reading the wrong one would score the wrong thing.
    """
    return " " if prompt_format in ("raw", "chat_prefill") else ""


def build_prompt(
    tok: PreTrainedTokenizerBase,
    subject: str,
    question: str,
    choices: list,
    prompt_format: str = "raw",
) -> str:
    """Render one question so that the very next token is the model's answer.

    * ``raw`` (main): the standard MMLU text ending in ``Answer:``, no chat
      template — the format used by lm-evaluation-harness and most published
      MMLU numbers.
    * ``chat_prefill`` (robustness check): the same text as a user message in
      the chat template, with the assistant's reply pre-filled as
      ``The answer is``.
    * ``chat`` / ``chat_instruction``: kept for the diagnostics only; the model
      mostly wants to start with "The" there, or (with the instruction) puts
      mass on letters but scores worse.
    """
    text = format_question(subject, question, choices)
    if prompt_format == "raw":
        return text
    if prompt_format == "chat_instruction":
        text = text.removesuffix("Answer:") + INSTRUCTION + "\nAnswer:"
    messages = [{"role": "user", "content": text}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if prompt_format == "chat_prefill":
        prompt += PREFILL
    return prompt


def make_batches(lengths: list[int], max_batch_tokens: int) -> list[list[int]]:
    """Group row indices into batches whose padded size stays under a token budget.

    Rows are sorted by length first so each batch has similar lengths (little
    padding). A single over-long row still gets its own batch.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    current: list[int] = []
    for i in order:
        longest = max(lengths[i], max((lengths[j] for j in current), default=0))
        if current and longest * (len(current) + 1) > max_batch_tokens:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def score_batch(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    prompts: list[str],
    letter_ids: list[int],
) -> dict[str, np.ndarray]:
    """One forward pass; return letter logits, full-vocab logsumexp and top token."""
    import torch

    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    enc = enc.to(model.device)
    # With left padding, give real tokens positions 0, 1, 2, ... so each row is
    # computed exactly as if it were alone (padding is also masked out).
    position_ids = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    with torch.inference_mode():
        hidden = model.get_decoder()(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            position_ids=position_ids,
        ).last_hidden_state[:, -1, :]  # final-layer state at the answer position
        lm_head = model.get_output_embeddings()
        h = hidden.float()
        bias = getattr(lm_head, "bias", None)
        # Letter logits in float32 (only 4 rows of the output matrix needed).
        letter_logits = h @ lm_head.weight[letter_ids].float().T
        if bias is not None:
            letter_logits += bias[letter_ids].float()
        # Full-vocabulary normaliser, also in float32 so it is consistent with the
        # letter logits (bf16 rounding made the "letter mass" exceed 1). Done in
        # vocabulary chunks so a float32 copy of the whole output matrix is never
        # held in memory at once.
        chunk_lse, chunk_max, chunk_arg = [], [], []
        for start in range(0, lm_head.weight.shape[0], 16384):
            w = lm_head.weight[start : start + 16384].float()
            z = h @ w.T
            if bias is not None:
                z += bias[start : start + 16384].float()
            chunk_lse.append(torch.logsumexp(z, dim=-1))
            m, a = z.max(dim=-1)
            chunk_max.append(m)
            chunk_arg.append(a + start)
        lse = torch.logsumexp(torch.stack(chunk_lse, dim=-1), dim=-1)
        best = torch.stack(chunk_max, dim=-1).argmax(dim=-1, keepdim=True)
        top = torch.stack(chunk_arg, dim=-1).gather(-1, best).squeeze(-1)
    return {
        "letter_logits": letter_logits.cpu().numpy().astype(np.float64),
        "logsumexp_full": lse.cpu().numpy().astype(np.float64),
        "top_token_id": top.cpu().numpy().astype(np.int64),
    }


def run_subject(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    df: pd.DataFrame,
    cfg: InferenceConfig,
    letter_ids: list[int],
    progress: Any | None = None,
) -> pd.DataFrame:
    """Score every question of one subject and return the cache rows."""
    prompts = [
        build_prompt(tok, r.subject, r.question, r.choices, cfg.prompt_format)
        for r in df.itertuples(index=False)
    ]
    lengths = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
    too_long = [n for n in lengths if n > cfg.max_length]
    if too_long:
        raise ValueError(f"{len(too_long)} prompts exceed max_length={cfg.max_length}")

    n = len(prompts)
    logits = np.zeros((n, len(LETTERS)))
    lse = np.zeros(n)
    top = np.zeros(n, dtype=np.int64)
    for batch in make_batches(lengths, cfg.max_batch_tokens):
        out = score_batch(model, tok, [prompts[i] for i in batch], letter_ids)
        logits[batch] = out["letter_logits"]
        lse[batch] = out["logsumexp_full"]
        top[batch] = out["top_token_id"]
        if progress is not None:
            progress.update(len(batch))

    rows = pd.DataFrame(
        {
            "question_id": df["question_id"].to_numpy(),
            "subject": df["subject"].to_numpy(),
            "category": df["category"].to_numpy(),
            "answer": df["answer"].to_numpy(),
            "n_prompt_tokens": lengths,
        }
    )
    for k, letter in enumerate(LETTERS):
        rows[f"logit_{letter}"] = logits[:, k]
    rows["logsumexp_full"] = lse
    rows["top_token_id"] = top
    rows["top_token"] = [tok.decode([t]) for t in top]
    return rows


def model_commit(cfg: InferenceConfig) -> str:
    """Git commit of the model weights actually loaded, read from the local HF cache.

    The cache stores files under ``.../snapshots/<commit>/``, so the commit can be
    read offline from where ``config.json`` was resolved.
    """
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(cfg.model_id, "config.json", revision=cfg.revision)
    if not isinstance(path, str):
        raise RuntimeError(f"{cfg.model_id} is not in the local Hugging Face cache")
    return Path(path).parent.name


def write_metadata(cfg: InferenceConfig, model: PreTrainedModel, letter_ids: list[int]) -> None:
    """Record exactly what produced the cache (model commit, versions, prompt)."""
    import torch
    import transformers

    meta = {
        "config": asdict(cfg),
        "model_commit": model_commit(cfg),
        "prompt_version": PROMPT_VERSION,
        "letter_token_ids": letter_ids,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    out = cfg.output_dir() / "_meta.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_cache(
    cache_dir: str | os.PathLike[str], short_name: str, split: str = "test"
) -> pd.DataFrame:
    """Read all cached subjects for one model into a single DataFrame, by question_id."""
    folder = Path(cache_dir) / short_name / split
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no cached logits in {folder}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values("question_id", ignore_index=True)


def letter_logits(df: pd.DataFrame) -> np.ndarray:
    """``(n, 4)`` array of the cached Aâ€“D logits."""
    return df[[f"logit_{x}" for x in LETTERS]].to_numpy(dtype=np.float64)


def letter_mass(df: pd.DataFrame) -> np.ndarray:
    """Probability (over the full vocabulary) that the next token is one of Aâ€“D."""
    z = letter_logits(df) - df["logsumexp_full"].to_numpy()[:, None]
    return np.exp(z).sum(axis=1)
