"""
Layer 3: model-as-judge with explicit, version-controlled rubrics.

Three axes, each scored 0/1/2 on an anchored scale. The judge is forced to
quote the supporting span BEFORE scoring (anti-bias: it must ground its own
verdict), and it returns a one-line justification kept for audit.

Axes
----
- FAITHFULNESS         : is every claim entailed by the cited snippet, with no
                         added facts.
- ANSWER_CORRECTNESS   : does the answer match the gold answer's meaning.
- CITATION_CORRECTNESS : does each citation actually support the specific claim
                         it is attached to (vs a plausible-but-wrong pointer).

Position-swap: for citation correctness we evaluate each (claim, cited
snippet) pair independently and also against a decoy snippet, then require the
real pairing to outscore the decoy. This catches a judge that rubber-stamps
any pairing.

The judge model id, temperature, seed and prompt version are all pinned in
JudgeConfig and recorded in the verdict, because the judge is a dependency
that drifts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from statistics import mean

from ..schema import GoldenCase, SUTOutput
from .client import JudgeClient

_DECOY_WORD = re.compile(r"[a-z0-9]+")


def _decoy_overlap(a: str, b: str) -> float:
    ta = set(_DECOY_WORD.findall((a or "").lower()))
    tb = set(_DECOY_WORD.findall((b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _pick_decoy(claim: str, cited_id: str, case: GoldenCase) -> str | None:
    """Pick the HARDEST decoy: the most lexically-similar snippet that is not
    the cited one. A plausible distractor makes the position-swap actually
    test whether the judge can resist a near-miss, rather than rubber-stamping
    against an obviously off-topic snippet.
    """
    others = [s for s in case.sources if s.id != cited_id]
    if not others:
        return None
    best = max(others, key=lambda s: (_decoy_overlap(claim, s.text), s.id))
    return best.id


# --------------------------------------------------------------------------- #
# Rubrics (version-controlled text - changing these bumps prompt_version)       #
# --------------------------------------------------------------------------- #
_SCALE = (
    "SCORE SCALE (choose exactly one):\n"
    "  2 = fully supported / fully correct, no added or contradicted facts.\n"
    "  1 = partially supported / partially correct, some unsupported detail.\n"
    "  0 = unsupported / incorrect / contradicts the source.\n"
)

FAITHFULNESS_RUBRIC = (
    "You are grading FAITHFULNESS. Is the ANSWER entailed by the CITED SNIPPET, "
    "with no facts added beyond it?\n"
    "First QUOTE the exact span of the snippet that supports (or fails to "
    "support) the answer. Then score.\n" + _SCALE
)

ANSWER_CORRECTNESS_RUBRIC = (
    "You are grading ANSWER CORRECTNESS. Does the ANSWER match the meaning of "
    "the GOLD ANSWER? Surface wording may differ.\n"
    "First QUOTE the part of the gold answer being matched. Then score.\n" + _SCALE
)

CITATION_CORRECTNESS_RUBRIC = (
    "You are grading CITATION CORRECTNESS. Does the CITED SNIPPET actually "
    "support the SPECIFIC CLAIM the citation is attached to? A snippet that is "
    "on-topic but does not support THIS claim scores low.\n"
    "First QUOTE the span that supports the claim (or state none exists). Then "
    "score.\n" + _SCALE
)

_SYSTEM = (
    "You are a strict, literal grader for a cited question-answering system. "
    "You never reward fluent text that is not supported by the cited source. "
    "You always quote the supporting span before you score. "
    "Respond ONLY with a JSON object: "
    '{"score": <0|1|2>, "supporting_span": "<quoted text>", '
    '"justification": "<one line>"}.'
)


@dataclass(frozen=True)
class AxisScore:
    axis: str
    score: int          # 0..2
    supporting_span: str
    justification: str

    @property
    def normalized(self) -> float:
        return self.score / 2.0


@dataclass
class JudgeVerdict:
    case_id: str
    axes: dict[str, AxisScore]
    judge_model_id: str
    prompt_fingerprint: str
    skipped: bool = False           # true when abstained / not applicable
    skip_reason: str = ""

    def axis_norm(self, axis: str) -> float | None:
        a = self.axes.get(axis)
        return a.normalized if a else None


def _build_user(axis: str, rubric: str, *, answer: str = "", gold_answer: str = "",
                snippet_text: str = "", claim: str = "") -> str:
    """Compose the user message. The trailing sentinel+JSON is what the offline
    FakeJudgeClient reads; a real judge simply ignores it and reads the prose."""
    from .client import FakeJudgeClient
    human_visible = (
        f"{rubric}\n\n"
        f"QUESTION/CLAIM: {claim}\n"
        f"ANSWER: {answer}\n"
        f"GOLD ANSWER: {gold_answer}\n"
        f"CITED SNIPPET: {snippet_text}\n"
    )
    payload = json.dumps({
        "axis": axis, "answer": answer, "gold_answer": gold_answer,
        "snippet_text": snippet_text, "claim": claim,
    })
    return human_visible + "\n" + FakeJudgeClient.SENTINEL + payload


def _ask(client: JudgeClient, axis: str, rubric: str, **kw) -> AxisScore:
    user = _build_user(axis, rubric, **kw)
    raw = client.complete(_SYSTEM, user)
    try:
        obj = json.loads(raw)
        score = int(obj["score"])
        if score not in (0, 1, 2):
            raise ValueError(f"score out of range: {score}")
    except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"judge returned malformed verdict for {axis}: {raw!r}") from exc
    return AxisScore(
        axis=axis,
        score=score,
        supporting_span=str(obj.get("supporting_span", "")),
        justification=str(obj.get("justification", "")),
    )


def judge_case(case: GoldenCase, out: SUTOutput, client: JudgeClient) -> JudgeVerdict:
    """Score one case on all three axes. Abstentions are not judged on
    faithfulness/correctness (there is no answer to grade); that behavior is
    measured by the deterministic abstention check and the metrics layer."""
    fingerprint = client.config.fingerprint(
        FAITHFULNESS_RUBRIC + ANSWER_CORRECTNESS_RUBRIC + CITATION_CORRECTNESS_RUBRIC
    )
    base = dict(
        case_id=case.id,
        judge_model_id=client.config.model_id,
        prompt_fingerprint=fingerprint,
    )

    if out.abstained or not out.answer:
        return JudgeVerdict(axes={}, skipped=True,
                            skip_reason="agent abstained / no answer to grade", **base)

    snippets = {s.id: s for s in case.sources}

    # ---- faithfulness: answer vs the union of cited snippets ------------- #
    cited_text = "\n".join(
        snippets[c.snippet_id].text
        for c in out.citations
        if c.snippet_id in snippets
    )
    faith = _ask(client, "faithfulness", FAITHFULNESS_RUBRIC,
                 answer=out.answer, snippet_text=cited_text, claim=case.question)

    # ---- answer correctness vs gold -------------------------------------- #
    if case.gold_answer:
        correct = _ask(client, "answer_correctness", ANSWER_CORRECTNESS_RUBRIC,
                       answer=out.answer, gold_answer=case.gold_answer,
                       claim=case.question)
    else:
        correct = AxisScore("answer_correctness", 2, "", "no gold answer (open)")

    # ---- citation correctness: per-pair, with a position-swapped decoy ---- #
    pair_scores: list[int] = []
    pair_spans: list[str] = []
    for c in out.citations:
        snip = snippets.get(c.snippet_id)
        if snip is None:
            pair_scores.append(0)
            pair_spans.append(f"{c.snippet_id}: unresolved")
            continue
        real = _ask(client, "citation_correctness", CITATION_CORRECTNESS_RUBRIC,
                    claim=c.claim, snippet_text=snip.text)
        # position-swap / decoy: score the same claim against the HARDEST
        # alternative snippet (most lexically-similar non-cited source), so the
        # guard tests resistance to a plausible distractor, not a giveaway.
        decoy_id = _pick_decoy(c.claim, c.snippet_id, case)
        decoy_score = 0
        if decoy_id is not None:
            decoy = _ask(client, "citation_correctness", CITATION_CORRECTNESS_RUBRIC,
                         claim=c.claim, snippet_text=snippets[decoy_id].text)
            decoy_score = decoy.score
        # require the real pairing to be at least as good as the decoy; if a
        # decoy beats the real pairing, the citation is a wrong pointer.
        effective = real.score if real.score >= decoy_score else 0
        pair_scores.append(effective)
        pair_spans.append(f"{c.snippet_id}:{real.supporting_span[:60]}")

    if pair_scores:
        # the WEAKEST citation sets the axis: a single plausible-but-wrong
        # pointer must not be hidden behind several correct ones. (Averaging
        # would let [2, 1] round back up to 2.)
        cit_score = min(pair_scores)
        cit = AxisScore("citation_correctness", cit_score,
                        " | ".join(pair_spans)[:240],
                        f"weakest of {len(pair_scores)} citation pair(s)")
    else:
        cit = AxisScore("citation_correctness", 0, "", "answer had no citations")

    return JudgeVerdict(
        axes={a.axis: a for a in (faith, correct, cit)},
        **base,
    )
