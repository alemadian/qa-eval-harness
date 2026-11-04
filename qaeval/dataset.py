"""
Loading, validating and slicing the golden dataset.

A golden dataset is one or more .jsonl files. Each non-blank line is one
GoldenCase. Loading is strict: a malformed line raises, with the file and
line number, so a bad case blocks the build instead of being skipped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable

from .schema import Adversarial, Difficulty, ExpectedBehavior, GoldenCase


def load_jsonl(path: str | Path) -> list[GoldenCase]:
    path = Path(path)
    cases: list[GoldenCase] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                case = GoldenCase.from_dict(json.loads(line))
            except (json.JSONDecodeError, ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
            if case.id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate case id {case.id!r}")
            seen.add(case.id)
            cases.append(case)
    return cases


def load_dir(path: str | Path) -> list[GoldenCase]:
    """Load and merge every *.jsonl under a directory (sorted, dedup across files)."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    cases: list[GoldenCase] = []
    seen: set[str] = set()
    for f in files:
        for case in load_jsonl(f):
            if case.id in seen:
                raise ValueError(f"duplicate case id across files: {case.id!r}")
            seen.add(case.id)
            cases.append(case)
    return cases


# --------------------------------------------------------------------------- #
# Slicing helpers - metrics are reported per slice so a regression points at    #
# the right layer (a source type, a difficulty, an adversarial bucket).         #
# --------------------------------------------------------------------------- #
def filter_cases(
    cases: Iterable[GoldenCase],
    *,
    split: str | None = None,
    difficulty: Difficulty | None = None,
    behavior: ExpectedBehavior | None = None,
    adversarial: Adversarial | None = None,
    predicate: Callable[[GoldenCase], bool] | None = None,
) -> list[GoldenCase]:
    out = []
    for c in cases:
        if split is not None and c.split != split:
            continue
        if difficulty is not None and c.difficulty is not difficulty:
            continue
        if behavior is not None and c.expected_behavior is not behavior:
            continue
        if adversarial is not None and c.adversarial is not adversarial:
            continue
        if predicate is not None and not predicate(c):
            continue
        out.append(c)
    return out


def slices_for(case: GoldenCase) -> list[str]:
    """Return the slice labels a case belongs to (for per-slice aggregation)."""
    labels = [
        f"split:{case.split}",
        f"difficulty:{case.difficulty.value}",
        f"behavior:{case.expected_behavior.value}",
    ]
    if case.adversarial:
        labels.append(f"adversarial:{case.adversarial.value}")
    # one slice per source type present in the fixture
    for st in sorted({s.source_type for s in case.sources}):
        labels.append(f"source_type:{st}")
    return labels
