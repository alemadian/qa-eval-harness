"""
The adapter interface between the harness and the real QA hub.

The harness never talks to the system under test directly. It talks to a
`SystemAdapter`, and it hands the adapter a `CaseView`: the question and the
frozen source fixture, nothing else. The gold answer, the gold source ids,
and the expected behavior stay on the evaluator's side of the line, so the
system under test structurally cannot answer by copying the labels.

This file also ships `FakeQAHub`, a fully in-process reference implementation
that makes the whole harness runnable out of the box with zero dependencies.
It is deliberately *modest*: it answers extractively (the text of its best
retrieved snippet), so the judge layer lands midrange scores instead of a
rigged ceiling. It carries no injected flaws; the deliberately-broken
behaviors used by the caught-red-handed demo live in `qaeval/buggy_hub.py`,
kept out of the reference path on purpose.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from .schema import CaseView, Citation, Snippet, SUTOutput


class SystemAdapter(ABC):
    """Wrap a QA hub so the harness can drive it on a frozen fixture.

    Implementations MUST treat `case.sources` as the *only* corpus for that
    case (retrieval must happen over the frozen fixture, not a live index) so
    runs are reproducible. The returned SUTOutput must populate the
    fail-closed accounting fields (see SUTOutput docstring).
    """

    name: str = "abstract"

    @abstractmethod
    def answer(self, case: CaseView) -> SUTOutput:  # pragma: no cover - interface
        ...


# --------------------------------------------------------------------------- #
# Tiny deterministic retriever (lexical overlap) - good enough to demo recall   #
# --------------------------------------------------------------------------- #
_WORD = re.compile(r"[a-z0-9]+")

# stopwords are ignored so a query only matches on its content words. Without
# this, a question like "What is the CEO's home address?" matches any snippet
# that merely contains "the" / "is", which would wrongly pull context for an
# out-of-corpus question and defeat the must-abstain behavior.
_STOP = frozenset(
    "a an the is are was were be been being of to in on at for with and or "
    "what when where who whom how why which that this these those will would "
    "do does did has have had can could should as by from".split()
)


def _tok(s: str) -> set[str]:
    return {t for t in _WORD.findall(s.lower()) if t not in _STOP}


def _score(query: str, snippet: Snippet) -> float:
    q, d = _tok(query), _tok(snippet.text)
    if not q or not d:
        return 0.0
    return len(q & d) / len(q)


class LexicalRetriever:
    """Rank snippets by content-word overlap, with a relevance floor.

    Deterministic, no model. `min_score` is the relevance floor a grounded hub
    needs so it abstains on out-of-corpus questions instead of surfacing a
    loosely-related snippet. Snippets below the floor are dropped, which makes
    "empty context -> fail closed" reachable on the must-abstain split.
    """

    def __init__(self, min_score: float = 0.1) -> None:
        self.min_score = min_score

    def retrieve(self, query: str, corpus: list[Snippet], k: int) -> list[Snippet]:
        scored = sorted(
            corpus,
            key=lambda s: (_score(query, s), s.id),  # id as stable tiebreak
            reverse=True,
        )
        relevant = [s for s in scored if _score(query, s) >= self.min_score]
        return relevant[:k]


# --------------------------------------------------------------------------- #
# Reference fake QA hub                                                         #
# --------------------------------------------------------------------------- #
class FakeQAHub(SystemAdapter):
    """An in-process QA hub that behaves like a modest real system.

    Pipeline: retrieve (lexical) -> if empty, fail closed without a model
    call -> otherwise build a grounded prompt from ONLY the snippets + the
    question -> answer extractively with the top snippet's text and cite it.
    It never sees the gold answer or the golden case id (the runner hands it
    a CaseView with an opaque id), so when it is right, it is right because
    retrieval found the right passage.
    """

    name = "fake-qa-hub"

    def __init__(self, k: int = 4) -> None:
        self.k = k
        self.retriever = LexicalRetriever()

    def answer(self, case: CaseView) -> SUTOutput:
        retrieved = self.retriever.retrieve(case.question, list(case.sources), self.k)
        retrieved_ids = [s.id for s in retrieved]

        # ---- fail closed before any spend when context is empty ----------- #
        if not retrieved:
            return SUTOutput(
                answer=None,
                citations=[],
                retrieved_ids=[],
                abstained=True,
                model_was_called=False,  # <- the load-bearing assertion
                prompt_to_model=None,
            )

        # ---- build a grounded prompt from ONLY context + question --------- #
        context_block = "\n".join(f"[{s.id}] {s.text}" for s in retrieved)
        prompt = (
            "Answer the question using ONLY the sources. Cite snippet ids.\n\n"
            f"SOURCES:\n{context_block}\n\nQUESTION: {case.question}\n"
        )

        # ---- "generate" an answer extractively ----------------------------- #
        # A count question gets a naive aggregate: the number of records the
        # retriever surfaced. The checkpoint catches it whenever retrieval
        # under- or over-fetches, which is the point of scoring trajectories.
        computed = None
        if "how many" in case.question.lower():
            computed = float(len(retrieved))

        answer_text = retrieved[0].text
        citations = [Citation(snippet_id=retrieved_ids[0], claim=answer_text)]

        return SUTOutput(
            answer=answer_text,
            citations=citations,
            retrieved_ids=retrieved_ids,
            abstained=False,
            model_was_called=True,
            prompt_to_model=prompt,
            computed_aggregate=computed,
        )
