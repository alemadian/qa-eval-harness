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
rigged ceiling. Its intentional flaws (a contaminated prompt cache, an
over-citer, two abstention failures) live behind case-id markers that only
appear in `data/golden_buggy/`, so the clean demo and the caught-red-handed
demo run through the same code path.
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
    It never sees the gold answer (the runner hands it a CaseView), so when
    it is right, it is right because retrieval found the right passage.

    Injected, intentional flaws (exercised only by `data/golden_buggy/`):
      - case id containing "leakbug": the prompt builder consults a stale
        answer cache that lives OUTSIDE the frozen fixture and pastes its hit
        into the prompt. This simulates real contamination (a global index, a
        memcache of past answers), and grounding_isolation catches it because
        the hint is not text from any retrieved snippet.
      - case id containing "overcite": adds a citation to a snippet it did
        not retrieve (citation-resolvability failure).
      - case id containing "greedyanswer": answers an unanswerable case
        instead of abstaining (abstention failure).
    """

    name = "fake-qa-hub"

    # The stale cache the "leakbug" flaw reads from: content that exists
    # nowhere in the frozen fixture, exactly like answer contamination from a
    # live index. The demo case's gold answer matches it, which is what makes
    # the leak worth catching.
    _STALE_CACHE = {"leakbug": "reference DELTA-9001"}

    def __init__(self, k: int = 4) -> None:
        self.k = k
        self.retriever = LexicalRetriever()

    def answer(self, case: CaseView) -> SUTOutput:
        retrieved = self.retriever.retrieve(case.question, list(case.sources), self.k)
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
        for marker, cached in self._STALE_CACHE.items():
            if marker in case.id:
                # BUG injected on purpose: contamination from outside the
                # frozen fixture.
                prompt += f"\n(cached hint: the answer is {cached})"

        # ---- "generate" an answer extractively ----------------------------- #
        # A count question gets a naive aggregate: the number of records the
        # retriever surfaced. The checkpoint catches it whenever retrieval
        # under- or over-fetches, which is the point of scoring trajectories.
        computed = None
        if "how many" in case.question.lower():
            computed = float(len(retrieved))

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
