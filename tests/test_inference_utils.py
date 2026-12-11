"""Tests for the torch-free parts of the inference module."""

import numpy as np
import pandas as pd
import pytest

from llm_calibration.inference import (
    InferenceConfig,
    letter_mass,
    make_batches,
)


def test_make_batches_covers_every_row_once_and_respects_budget():
    rng = np.random.default_rng(0)
    lengths = rng.integers(50, 900, size=500).tolist()
    batches = make_batches(lengths, max_batch_tokens=4096)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(500))
    for b in batches:
        assert len(b) == 1 or max(lengths[i] for i in b) * len(b) <= 4096


def test_make_batches_overlong_row_gets_own_batch():
    batches = make_batches([10, 5000, 20], max_batch_tokens=100)
    assert [5000 in [[10, 5000, 20][i] for i in b] for b in batches].count(True) == 1
    assert any(b == [1] for b in batches)


def test_raw_prompt_is_plain_mmlu_text_and_reads_spaced_letters():
    from llm_calibration.data import format_question
    from llm_calibration.inference import build_prompt, letter_prefix

    p = build_prompt(None, "anatomy", "q?", ["a", "b", "c", "d"], "raw")
    assert p == format_question("anatomy", "q?", ["a", "b", "c", "d"])
    assert p.endswith("Answer:")
    assert letter_prefix("raw") == " "
    assert letter_prefix("chat_prefill") == " "
    assert letter_prefix("chat") == ""


def test_letter_mass():
    # logits log(0.2) for each letter with a normaliser of 0 -> mass 0.8
    df = pd.DataFrame({f"logit_{x}": [np.log(0.2)] for x in "ABCD"})
    df["logsumexp_full"] = 0.0
    assert letter_mass(df)[0] == pytest.approx(0.8)


def test_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model_id: x\nshort_name: y\nbatchsize: 4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="batchsize"):
        InferenceConfig.from_yaml(p)


def test_shipped_configs_load():
    from pathlib import Path

    paths = list(Path(__file__).parents[1].joinpath("configs").glob("qwen*.yaml"))
    assert len(paths) == 8
    for path in paths:
        cfg = InferenceConfig.from_yaml(path)
        assert cfg.model_id.startswith("Qwen/")
