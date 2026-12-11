"""Every decimal number in the README and report must come from a file in results/.

This enforces the project rule "don't invent results": each number written in the
documents must match (at the precision written) a value in results/tables/*.csv or the
generated results/tables/report_tables.md. Reference IDs (arXiv numbers) are exempt.
"""

import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
TABLES = ROOT / "results" / "tables"
NUMBER = re.compile(r"(?<![\w.])\d+\.\d+(?![\w])")
EXEMPT = {"2107.07511", "2406.04127", "2412.15115"}  # arXiv identifiers


def _known_numbers() -> set[str]:
    known = set(NUMBER.findall((TABLES / "report_tables.md").read_text(encoding="utf-8")))
    for f in TABLES.glob("*.csv"):
        df = pd.read_csv(f)
        for col in df.select_dtypes("number").columns:
            for v in df[col].dropna().unique():
                for d in (1, 2, 3, 4):
                    known.add(f"{v:.{d}f}")
                known.add(f"{100 * v:.1f}")
    return known


@pytest.mark.parametrize("doc", ["README.md", "report/report.md"])
def test_document_numbers_come_from_results(doc):
    if not (TABLES / "report_tables.md").exists():
        pytest.skip("results not generated")
    text = (ROOT / doc).read_text(encoding="utf-8")
    missing = sorted(set(NUMBER.findall(text)) - _known_numbers() - EXEMPT)
    assert not missing, f"{doc} has numbers not found in results/: {missing}"
