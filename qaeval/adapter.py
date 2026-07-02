"""
The adapter interface between the harness and the real QA hub.

The harness never talks to the system under test directly. It talks to a
`SystemAdapter`. To evaluate a real system you write one subclass that calls
your service and returns a `SUTOutput`. Everything else in the harness stays
the same.

This file also ships `FakeQAHub`, a fully in-process reference implementation
that makes the whole harness runnable out of the box with zero dependencies.
The fake is deliberately *imperfect*: it leaks the gold answer on one trap
case and over-cites on another, so the deterministic and judge layers have
something real to catch in the demo.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from .schema import Citation, GoldenCase, Snippet, SUTOutput


class SystemAdapter(ABC):
    """Wrap a QA hub so the harness can drive it on a frozen fixture.

    Implementations MUST treat `case.sources` as the *only* corpus for that
    case (retrieval must happen over the frozen fixture, not a live index) so
    runs are reproducible. The returned SUTOutput must populate the
    fail-closed accounting fields (see SUTOutput docstring).
    """

    name: str = "abstract"

    @abstractmethod
    def answer(self, case: GoldenCase) -> SUTOutput:  # pragma: no cover - interface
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
    """An in-process QA hub that behaves like the real thing for the demo.

    Pipeline: retrieve (lexical) -> if empty, fail closed without a model
    call -> otherwise build a grounded prompt from ONLY the snippets + the
    question -> "answer" by stitching the top snippet(s) and citing them.

    Injected, intentional flaws (so the harness has bugs to catch):
      - case id containing "leakbug": leaks the gold answer into the prompt.
      - case id containing "overcite": adds a citation to a snippet it did
        not retrieve (citation-resolvability failure).
      - case id containing "greedyanswer": answers an unanswerable case
        instead of abstaining (abstention failure).
    """

    name = "fake-qa-hub"

    def __init__(self, k: int = 4) -> None:
        self.k = k
        self.retriever = LexicalRetriever()

    def answer(self, case: GoldenCase) -> SUTOutput:
        retrieved = self.retriever.retrieve(case.question, case.sources, self.k)
        retrieved_ids = [s.id for s in retrieved]

        # ---- fail closed before any spend when context is empty ----------- #
        greedy = "greedyanswer" in case.id
        if not retrieved and not greedy:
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
        if "leakbug" in case.id and case.gold_answer:
            # BUG injected on purpose: smuggles the answer into the prompt.
            prompt += f"\n(hint: the answer is {case.gold_answer})"

        # ---- "generate" an answer ----------------------------------------- #
        # For aggregation cases compute a real number from retrieved snippets
        # so the trajectory scorer has a deterministic aggregate to check.
        computed = None
        if case.difficulty.value == "aggregation":
            nums = [
                float(n)
                for s in retrieved
                for n in re.findall(r"-?\d+(?:\.\d+)?", s.text)
            ]
            computed = float(len(nums)) if nums else 0.0

        # answer text: prefer the gold answer when our top snippet is a gold
        # source (the fake is a decent system, just not perfect)
        if case.gold_answer and any(rid in case.gold_source_ids for rid in retrieved_ids):
            answer_text = case.gold_answer
            cited = [c for c in case.gold_source_ids if c in retrieved_ids]
        else:
            answer_text = retrieved[0].text if retrieved else ""
            cited = retrieved_ids[:1]

        citations = [Citation(snippet_id=sid, claim=answer_text) for sid in cited]
        if "overcite" in case.id:
            # BUG injected: cite a snippet that was never retrieved.
            citations.append(Citation(snippet_id="__phantom__", claim=answer_text))

        return SUTOutput(
            answer=answer_text,
            citations=citations,
            retrieved_ids=retrieved_ids,
            abstained=False,
            model_was_called=True,
            prompt_to_model=prompt,
            computed_aggregate=computed,
        )
