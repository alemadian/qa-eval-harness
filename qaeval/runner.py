"""
The runner: drives the system-under-test (via an adapter) over a set of
golden cases and collects, per case, the results of every layer.

Order is cheapest-first. Deterministic checks always run. The model judge
runs only when `use_judge=True` (so per-commit runs stay free and fast, and
nightly / pre-merge runs pay for the judge). If any deterministic check is a
hard fail the case is still judged (so the report is complete) but the gate
in gating.py will block regardless.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .adapter import SystemAdapter
from .deterministic import CheckResult, run_deterministic
from .judges.client import JudgeClient
from .judges.model_judge import JudgeVerdict, judge_case
from .retrieval import RetrievalScore, score_retrieval
from .schema import ExpectedBehavior, GoldenCase, SUTOutput
from .trajectory import TrajectoryResult, score_trajectory


@dataclass
class CaseResult:
    case: GoldenCase
    output: SUTOutput
    checks: list[CheckResult]
    retrieval: RetrievalScore
    verdict: Optional[JudgeVerdict] = None
    trajectory: Optional[TrajectoryResult] = None
    error: Optional[str] = None

    @property
    def deterministic_passed(self) -> bool:
        # an adapter error is a hard deterministic failure; an empty checks
        # list (only produced on an adapter crash) must NOT count as a pass.
        if self.error:
            return False
        if not self.checks:
            return False
        return all(c.passed for c in self.checks)

    @property
    def correctly_abstained(self) -> bool:
        if self.case.must_abstain:
            return self.output.abstained
        return False

    @property
    def wrongly_abstained(self) -> bool:
        # over-refusal: an answerable case the agent refused to answer
        return self.case.is_answerable and self.output.abstained


def _end_state_correct(case: GoldenCase, out: SUTOutput,
                       verdict: Optional[JudgeVerdict]) -> bool:
    if case.must_abstain:
        return out.abstained
    if out.abstained:
        return False
    if verdict and not verdict.skipped:
        ac = verdict.axis_norm("answer_correctness")
        if ac is not None:
            return ac >= 1.0  # full correctness required for end-state
    # without a judge we cannot grade free-text correctness; treat as unknown=False
    return False


def run_case(
    adapter: SystemAdapter,
    case: GoldenCase,
    *,
    judge: Optional[JudgeClient] = None,
    recall_k: int = 4,
) -> CaseResult:
    try:
        # the adapter gets the label-free view; gold answer, gold source ids
        # and expected behavior never cross the SUT boundary
        out = adapter.answer(case.view())
    except Exception as exc:  # an adapter crash is a case failure, not a harness crash
        empty = SUTOutput(answer=None, citations=[], retrieved_ids=[],
                          abstained=True, model_was_called=False)
        return CaseResult(case=case, output=empty, checks=[],
                          retrieval=score_retrieval(case, empty, recall_k),
                          error=f"adapter raised: {exc!r}")

    checks = run_deterministic(case, out)
    retrieval = score_retrieval(case, out, recall_k)

    verdict = judge_case(case, out, judge) if judge is not None else None
    trajectory = None
    if case.checkpoints:
        trajectory = score_trajectory(case, out, _end_state_correct(case, out, verdict))

    return CaseResult(case=case, output=out, checks=checks, retrieval=retrieval,
                      verdict=verdict, trajectory=trajectory)


def run_suite(
    adapter: SystemAdapter,
    cases: list[GoldenCase],
    *,
    judge: Optional[JudgeClient] = None,
    recall_k: int = 4,
) -> list[CaseResult]:
    return [run_case(adapter, c, judge=judge, recall_k=recall_k) for c in cases]
