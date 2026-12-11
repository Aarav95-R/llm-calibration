"""Shared helpers for the analysis scripts (Phases 4-6): read the cache, no torch."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from llm_calibration.inference import letter_logits, letter_mass, load_cache


@dataclass(frozen=True)
class ModelData:
    """Everything the analyses need about one cached model, row-aligned by question."""

    short_name: str
    label: str
    prompt_format: str
    quantised: bool
    logits: NDArray[np.float64]
    labels: NDArray[np.int64]
    mass: NDArray[np.float64]
    subject: NDArray[np.str_]
    category: NDArray[np.str_]

    def ident(self) -> dict[str, Any]:
        """Identifying columns for results tables."""
        return {
            "model": self.short_name,
            "label": self.label,
            "prompt_format": self.prompt_format,
            "quantised": self.quantised,
        }


def load_analysis_config(path: str | Path) -> dict[str, Any]:
    """Read configs/analysis.yaml."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_model_data(cache_dir: str, short_name: str, label: str, split: str) -> ModelData:
    """Load one model's cached logits plus labels, letter mass, subject and category."""
    df: pd.DataFrame = load_cache(cache_dir, short_name, split)
    meta = json.loads((Path(cache_dir) / short_name / split / "_meta.json").read_text("utf-8"))
    return ModelData(
        short_name=short_name,
        label=label,
        prompt_format=meta["config"]["prompt_format"],
        quantised=bool(meta["config"]["load_in_4bit"]),
        logits=letter_logits(df),
        labels=df["answer"].to_numpy(dtype=np.int64),
        mass=letter_mass(df),
        subject=df["subject"].to_numpy(dtype=str),
        category=df["category"].to_numpy(dtype=str),
    )
