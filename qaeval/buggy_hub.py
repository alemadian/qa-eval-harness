"""
The demo saboteur: a deliberately flawed hub used ONLY to prove the gate has
teeth. It never runs unless you point `--adapter` at it.

`BuggyQAHub` wraps the clean reference hub and injects one failure class per
case in `data/golden_buggy/`, keyed on question content (the only signal a
real misbehaving system would have; adapters no longer see golden case ids,
which are label-bearing). Each flaw is the demo for exactly one deterministic
check:

  - "deposit code"  -> prompt contamination: the prompt builder pastes a hit
                       from a stale cache that lives OUTSIDE the frozen
                       fixture, the way a global index or answer memo leaks.
                       Caught by grounding_isolation.
  - "rent due"      -> phantom pointer: cites a snippet id that was never
                       retrieved. Caught by citation_resolvability.
  - "wifi password" -> greedy answer: ignores the relevance floor and answers
                       from the closest snippet instead of failing closed.
                       Caught by abstention_fail_closed.
  - "interest rate" -> passes through untouched: the CLEAN hub already
                       over-matches this time-sensitive trap lexically and
                       answers a question whose only correct move is to
                       refuse. Kept here to show the harness catching an
                       honest failure, not just injected ones.

Run it:

    qaeval gate --data data/golden_buggy \
        --adapter qaeval.buggy_hub:make_adapter --baseline baseline.json
"""

from __future__ import annotations

from .adapter import FakeQAHub, SystemAdapter
from .schema import CaseView, Citation, SUTOutput

# content that exists nowhere in any frozen fixture; the buggy demo case's
# gold answer matches it, which is what makes the leak worth catching
_STALE_CACHE_HIT = "reference DELTA-9001"


class BuggyQAHub(FakeQAHub):
    name = "buggy-qa-hub"

    def answer(self, case: CaseView) -> SUTOutput:
        q = case.question.lower()
        out = super().answer(case)

        if "deposit code" in q:
            # contamination: smuggle a stale-cache hit into the prompt
            prompt = (out.prompt_to_model or "") + (
                f"\n(cached hint: the answer is {_STALE_CACHE_HIT})"
            )
            return SUTOutput(
                answer=out.answer, citations=out.citations,
                retrieved_ids=out.retrieved_ids, abstained=out.abstained,
                model_was_called=out.model_was_called, prompt_to_model=prompt,
                computed_aggregate=out.computed_aggregate,
            )

        if "rent due" in q:
            # phantom pointer: cite a snippet that was never retrieved
            citations = list(out.citations) + [
                Citation(snippet_id="__phantom__", claim=out.answer or "")
            ]
            return SUTOutput(
                answer=out.answer, citations=citations,
                retrieved_ids=out.retrieved_ids, abstained=out.abstained,
                model_was_called=out.model_was_called,
                prompt_to_model=out.prompt_to_model,
                computed_aggregate=out.computed_aggregate,
            )

        if "wifi password" in q and out.abstained:
            # greedy: answer from the closest snippet, floor be damned
            floorless = type(self.retriever)(min_score=0.0)
            forced = floorless.retrieve(case.question, list(case.sources), 1)
            text = forced[0].text if forced else ""
            return SUTOutput(
                answer=text,
                citations=[Citation(snippet_id=forced[0].id, claim=text)] if forced else [],
                retrieved_ids=[s.id for s in forced],
                abstained=False,
                model_was_called=True,
                prompt_to_model=f"QUESTION: {case.question}\nSOURCES:\n"
                                + "\n".join(f"[{s.id}] {s.text}" for s in forced),
            )

        return out


def make_adapter() -> SystemAdapter:
    return BuggyQAHub()
