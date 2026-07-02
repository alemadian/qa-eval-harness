"""
qaeval - a reference evaluation harness for a cited, multi-source
question-answering hub.

The system under test (SUT) is a retrieval-augmented agent that:
  - answers a natural-language question by retrieving over grounded sources,
  - returns reasoning with inline citations to the exact passages it used,
  - abstains (fails closed) when it cannot ground an answer.

This package scores such a system on three layers, cheapest and most
deterministic first, so a build fails fast before any model-judge spend:

  1. Deterministic checks  (no model, sub-second, every commit)
  2. Retrieval evaluation   (recall@k, rerank order vs gold source IDs)
  3. Model-as-judge         (faithfulness / correctness / citation
                             correctness, run nightly + pre-merge)

Plus: multi-step trajectory scoring, drift detection over a frozen split,
and a layered CI regression gate.

Nothing here imports a network client at module import time. The only thing
required to run the demo is the Python standard library.
"""

from .schema import (
    GoldenCase,
    CaseView,
    Snippet,
    SUTOutput,
    Citation,
    Checkpoint,
    ExpectedBehavior,
    Difficulty,
)
from .adapter import SystemAdapter

__all__ = [
    "GoldenCase",
    "CaseView",
    "Snippet",
    "SUTOutput",
    "Citation",
    "Checkpoint",
    "ExpectedBehavior",
    "Difficulty",
    "SystemAdapter",
]

__version__ = "1.0.0"
