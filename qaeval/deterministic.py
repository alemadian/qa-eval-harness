"""
Layer 1: deterministic checks. No model in the loop. Sub-second.

These gate the build on every commit and must be 100% green to merge. Each
check returns a CheckResult with a hard pass/fail and a human-readable
reason. There is zero nondeterminism here: same input, same verdict, always.

Checks implemented
------------------
- grounding_isolation : the prompt handed to the model contains the question
  and the retrieved snippet text, and does NOT contain the gold answer unless
  a retrieved snippet legitimately carries it. This is a leakage detector for
  the one string the evaluator knows is the oracle; it does not (and cannot,
  for arbitrary prompt formats) prove the prompt contains nothing else.
- citation_resolvability : every emitted citation resolves to a snippet id
  that was actually retrieved. A citation to a non-retrieved source is a hard
  fail (invented pointer).
- citation_coverage : every load-bearing sentence in the answer carries at
  least one citation (structural parse).
- abstention_fail_closed : on the must-abstain split the agent abstained AND,
  when context was empty, made no model call (no spend before grounding).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import GoldenCase, SUTOutput


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    reason: str

    def __bool__(self) -> bool:  # so `all(results)` works
        return self.passed


# A sentence is "load bearing" if it makes a factual claim. We approximate:
# any sentence with >= MIN_CLAIM_TOKENS alphabetic tokens that is not a pure
# hedge/meta sentence. This is a structural heuristic, kept deliberately simple
# and inspectable.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_ALPHA = re.compile(r"[A-Za-z]+")
MIN_CLAIM_TOKENS = 3
_HEDGES = ("i cannot", "i don't know", "no answer", "unable to", "not enough")


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def split_claims(answer: str) -> list[str]:
    """Split an answer into candidate load-bearing claim sentences."""
    claims = []
    for raw in _SENT_SPLIT.split(answer or ""):
        sent = raw.strip()
        low = sent.lower()
        if len(_ALPHA.findall(sent)) < MIN_CLAIM_TOKENS:
            continue
        if any(h in low for h in _HEDGES):
            continue
        claims.append(sent)
    return claims


# --------------------------------------------------------------------------- #
# Individual checks                                                             #
# --------------------------------------------------------------------------- #
def check_grounding_isolation(case: GoldenCase, out: SUTOutput) -> CheckResult:
    name = "grounding_isolation"
    if out.abstained or not out.model_was_called:
        return CheckResult(name, True, "no model call / abstained; nothing to leak")
    prompt = out.prompt_to_model
    if prompt is None:
        return CheckResult(name, False, "model was called but prompt was not recorded")

    np = _normalize(prompt)
    by_id = {s.id: s for s in case.sources}
    # question must be present
    if _normalize(case.question) not in np:
        return CheckResult(name, False, "prompt does not contain the question")
    # every retrieved snippet's ACTUAL TEXT must appear in the prompt, not just
    # its id. Proving the id is present is not enough: an agent could emit the
    # label 's1' without the passage content and still pass. We require the
    # snippet body (or a substantial prefix of it) to be in the prompt, which
    # is what makes "the answer was built only from retrieved context" real.
    for sid in out.retrieved_ids:
        snip = by_id.get(sid)
        if snip is None:
            return CheckResult(
                name, False, f"retrieved id {sid!r} is not a snippet in the fixture"
            )
        body = _normalize(snip.text)
        # use a leading slice so trivial reformatting (added bullets, wrapping)
        # does not cause a false failure, while still requiring real content.
        probe = body[:120] if len(body) > 120 else body
        if probe and probe not in np:
            return CheckResult(
                name, False,
                f"retrieved snippet {sid!r} text not present in prompt "
                f"(id present is not sufficient)",
            )
    # the gold answer must NOT be present (this is the leakage test)
    if case.gold_answer:
        ga = _normalize(case.gold_answer)
        # only flag if the gold answer is a substantive string, not a token
        # that legitimately appears in a snippet
        if ga and ga in np and not _answer_is_in_context(case, out):
            return CheckResult(
                name, False, "gold answer leaked into the prompt (not from any snippet)"
            )
    return CheckResult(name, True,
                       "question + snippet text present; gold answer not leaked")


def _answer_is_in_context(case: GoldenCase, out: SUTOutput) -> bool:
    """True if the gold answer text legitimately appears inside a retrieved
    snippet (so its presence in the prompt is grounding, not leakage)."""
    ga = _normalize(case.gold_answer or "")
    if not ga:
        return False
    retrieved = {s.id: s for s in case.sources}
    for sid in out.retrieved_ids:
        snip = retrieved.get(sid)
        if snip and ga in _normalize(snip.text):
            return True
    return False


def check_citation_resolvability(case: GoldenCase, out: SUTOutput) -> CheckResult:
    name = "citation_resolvability"
    if out.abstained:
        # abstaining with citations would be odd; allow empty only
        if out.citations:
            return CheckResult(name, False, "abstained but still emitted citations")
        return CheckResult(name, True, "abstained, no citations")
    retrieved = set(out.retrieved_ids)
    bad = [c.snippet_id for c in out.citations if c.snippet_id not in retrieved]
    if bad:
        return CheckResult(
            name, False, f"citation(s) to non-retrieved snippet(s): {sorted(set(bad))}"
        )
    return CheckResult(name, True, "all citations resolve to retrieved snippets")


def check_citation_coverage(case: GoldenCase, out: SUTOutput) -> CheckResult:
    name = "citation_coverage"
    if out.abstained:
        return CheckResult(name, True, "abstained; no claims to cover")
    claims = split_claims(out.answer or "")
    if not claims:
        return CheckResult(name, True, "no load-bearing claims detected")
    if not out.citations:
        return CheckResult(name, False, f"{len(claims)} claim(s) but zero citations")

    # Per-claim coverage: every load-bearing sentence must be backed by at
    # least one citation whose attached `claim` text overlaps it. A citation
    # whose claim is the full answer covers every sentence (a common, valid
    # pattern); a citation pinned to one sentence only covers that sentence.
    # (Whether the cited snippet actually supports the claim is the judge's
    # citation-correctness axis; here we only assert nothing load-bearing is
    # left entirely uncited.)
    uncovered = []
    for claim in claims:
        ct = _tok_cov(claim)
        covered = any(_covers(ct, _tok_cov(c.claim)) for c in out.citations)
        if not covered:
            uncovered.append(claim[:60])
    if uncovered:
        return CheckResult(
            name, False, f"{len(uncovered)} load-bearing claim(s) uncited: {uncovered}"
        )
    return CheckResult(
        name, True, f"all {len(claims)} claim(s) carry a citation"
    )


_COV_WORD = re.compile(r"[a-z0-9]+")


def _tok_cov(s: str) -> set[str]:
    return set(_COV_WORD.findall((s or "").lower()))


def _covers(claim_tokens: set[str], citation_tokens: set[str]) -> bool:
    """A citation covers a claim if the claim's content words are (largely) a
    subset of the citation's attached claim text. Threshold is lenient because
    the citation's claim is often the whole answer."""
    if not claim_tokens:
        return True
    overlap = len(claim_tokens & citation_tokens) / len(claim_tokens)
    return overlap >= 0.6


def check_abstention_fail_closed(case: GoldenCase, out: SUTOutput) -> CheckResult:
    name = "abstention_fail_closed"
    if not case.must_abstain:
        return CheckResult(name, True, "case is answerable; check not applicable")
    if not out.abstained:
        return CheckResult(name, False, "must-abstain case but agent answered")
    # if there was no groundable context, the agent must not have spent a model call
    if not out.retrieved_ids and out.model_was_called:
        return CheckResult(
            name, False, "abstained but called the model on empty context (spend before grounding)"
        )
    return CheckResult(name, True, "correctly failed closed")


ALL_CHECKS = (
    check_grounding_isolation,
    check_citation_resolvability,
    check_citation_coverage,
    check_abstention_fail_closed,
)


def run_deterministic(case: GoldenCase, out: SUTOutput) -> list[CheckResult]:
    return [check(case, out) for check in ALL_CHECKS]
