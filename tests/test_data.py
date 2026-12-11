from collections import Counter

import pytest

from llm_calibration.data import (
    CATEGORIES,
    SUBCATEGORIES,
    SUBJECTS,
    format_question,
    subject_category,
)


def test_57_subjects_with_official_category_sizes():
    assert len(SUBJECTS) == 57
    counts = Counter(subject_category(s) for s in SUBJECTS)
    assert counts == {"STEM": 18, "humanities": 13, "social sciences": 12, "other": 14}


def test_every_subcategory_belongs_to_exactly_one_category():
    for sub in set(SUBCATEGORIES.values()):
        assert sum(sub in subs for subs in CATEGORIES.values()) == 1


def test_format_question():
    text = format_question("high_school_physics", "  What is 2+2? ", ["3", "4", "5", "22"])
    assert text == (
        "The following are multiple choice questions (with answers) about "
        "high school physics.\n\n"
        "What is 2+2?\nA. 3\nB. 4\nC. 5\nD. 22\nAnswer:"
    )


def test_format_question_rejects_wrong_number_of_choices():
    with pytest.raises(ValueError):
        format_question("anatomy", "q", ["a", "b", "c"])
