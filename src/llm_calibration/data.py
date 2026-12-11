"""MMLU loading, prompt formatting and the official subject categories.

The prompt follows the original MMLU format (Hendrycks et al., 2021), put inside
the model's chat template because these are instruction-tuned models::

    The following are multiple choice questions (with answers) about high school physics.

    <question>
    A. <choice 0>
    B. <choice 1>
    C. <choice 2>
    D. <choice 3>
    Answer:

We then read the model's next-token scores for the four letters. Nothing is
generated, so there is no answer parsing that could fail silently.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

LETTERS: tuple[str, ...] = ("A", "B", "C", "D")

# Official mapping from hendrycks/test categories.py (verified against the source).
SUBCATEGORIES: dict[str, str] = {
    "abstract_algebra": "math",
    "anatomy": "health",
    "astronomy": "physics",
    "business_ethics": "business",
    "clinical_knowledge": "health",
    "college_biology": "biology",
    "college_chemistry": "chemistry",
    "college_computer_science": "computer science",
    "college_mathematics": "math",
    "college_medicine": "health",
    "college_physics": "physics",
    "computer_security": "computer science",
    "conceptual_physics": "physics",
    "econometrics": "economics",
    "electrical_engineering": "engineering",
    "elementary_mathematics": "math",
    "formal_logic": "philosophy",
    "global_facts": "other",
    "high_school_biology": "biology",
    "high_school_chemistry": "chemistry",
    "high_school_computer_science": "computer science",
    "high_school_european_history": "history",
    "high_school_geography": "geography",
    "high_school_government_and_politics": "politics",
    "high_school_macroeconomics": "economics",
    "high_school_mathematics": "math",
    "high_school_microeconomics": "economics",
    "high_school_physics": "physics",
    "high_school_psychology": "psychology",
    "high_school_statistics": "math",
    "high_school_us_history": "history",
    "high_school_world_history": "history",
    "human_aging": "health",
    "human_sexuality": "culture",
    "international_law": "law",
    "jurisprudence": "law",
    "logical_fallacies": "philosophy",
    "machine_learning": "computer science",
    "management": "business",
    "marketing": "business",
    "medical_genetics": "health",
    "miscellaneous": "other",
    "moral_disputes": "philosophy",
    "moral_scenarios": "philosophy",
    "nutrition": "health",
    "philosophy": "philosophy",
    "prehistory": "history",
    "professional_accounting": "other",
    "professional_law": "law",
    "professional_medicine": "health",
    "professional_psychology": "psychology",
    "public_relations": "politics",
    "security_studies": "politics",
    "sociology": "culture",
    "us_foreign_policy": "politics",
    "virology": "health",
    "world_religions": "philosophy",
}

CATEGORIES: dict[str, tuple[str, ...]] = {
    "STEM": ("physics", "chemistry", "biology", "computer science", "math", "engineering"),
    "humanities": ("history", "philosophy", "law"),
    "social sciences": ("politics", "culture", "economics", "geography", "psychology"),
    "other": ("other", "business", "health"),
}

SUBJECTS: tuple[str, ...] = tuple(sorted(SUBCATEGORIES))


def subject_category(subject: str) -> str:
    """Top-level MMLU category (STEM / humanities / social sciences / other) of a subject."""
    sub = SUBCATEGORIES[subject]
    for cat, subs in CATEGORIES.items():
        if sub in subs:
            return cat
    raise KeyError(subject)  # unreachable if the tables are consistent


def format_subject(subject: str) -> str:
    """``high_school_physics`` -> ``high school physics``."""
    return subject.replace("_", " ")


def format_question(subject: str, question: str, choices: Sequence[str]) -> str:
    """Render one zero-shot MMLU question in the standard format, ending in ``Answer:``."""
    if len(choices) != len(LETTERS):
        raise ValueError(f"expected {len(LETTERS)} choices, got {len(choices)}")
    lines = [
        "The following are multiple choice questions (with answers) about "
        f"{format_subject(subject)}.",
        "",
        question.strip(),
    ]
    lines += [
        f"{letter}. {str(choice).strip()}" for letter, choice in zip(LETTERS, choices, strict=True)
    ]
    lines.append("Answer:")
    return "\n".join(lines)


def load_mmlu(split: str = "test") -> pd.DataFrame:
    """Load all 57 MMLU subjects for one split from the Hugging Face Hub (cached locally).

    Returns a DataFrame with columns ``question_id`` (row index within the split of
    the ``all`` config, a stable key), ``subject``, ``category``, ``question``,
    ``choices`` (list of 4 strings) and ``answer`` (int 0–3).
    """
    from datasets import load_dataset  # imported lazily: not needed for analysis/tests

    ds = load_dataset("cais/mmlu", "all", split=split)
    df = ds.to_pandas()
    df.insert(0, "question_id", range(len(df)))
    df["choices"] = df["choices"].map(list)
    df["answer"] = df["answer"].astype(int)
    unknown = set(df["subject"]) - set(SUBCATEGORIES)
    if unknown:
        raise ValueError(f"unexpected subjects in MMLU: {sorted(unknown)}")
    df.insert(2, "category", df["subject"].map(subject_category))
    return df
