"""
Metrics aggregation.

Turns a list of CaseResult into a single, serializable scoreboard: headline
metrics, per-slice breakdowns, and per-case detail. The headline numbers are
exactly the ones in the design doc:

  - faithfulness_rate        (judge, answerable cases)
  - answer_correctness       (judge, answerable cases)
  - citation_precision       (judge citation-correctness axis)
  - citation_coverage        (deterministic check pass rate)
  - abstention_recall        (must-abstain split)
  - over_refusal_rate        (answerable split)
  - retrieval_recall_at_k    (mean over cases with gold sources)
  - rerank_mrr               (mean reciprocal rank of first gold hit)
  - multi_step_task_success  (trajectory cases only)
  - deterministic_pass_rate  (all cases)

A judge axis score is "good" when its normalized value (0..1) is >= the
PASS_THRESHOLD anchor (i.e. the judge gave it a 2/2). This binarization is
intentional: faithfulness "rate" is a fraction of fully-faithful answers, not
an average of partial credit, because a partially-faithful answer is still an
answer with an unsupported claim in it.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Iterable, Optional

from .dataset import slices_for
from .runner import CaseResult

PASS_THRESHOLD = 1.0  # normalized judge score required to count as "good"


def _safe_mean(xs: list[float]) -> Optional[float]:
    return mean(xs) if xs else None


@dataclass
class SliceMetrics:
    n: int
    deterministic_pass_rate: Optional[float]
    faithfulness_rate: Optional[float]
    answer_correctness: Optional[float]
    citation_precision: Optional[float]
    retrieval_recall_at_k: Optional[float]


@dataclass
class Scoreboard:
    n_cases: int
    headline: dict[str, Optional[float]]
    slices: dict[str, dict]
    per_case: list[dict]
    judge_used: bool
    # the judge is a pinned dependency; its identity travels with every
    # scoreboard so a baseline diff shows when the judge itself changed
    judge_model_id: Optional[str] = None
    judge_prompt_fingerprint: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _judge_good(result: CaseResult, axis: str) -> Optional[bool]:
    v = result.verdict
    if v is None or v.skipped:
        return None
    norm = v.axis_norm(axis)
    if norm is None:
        return None
    return norm >= PASS_THRESHOLD


def _collect_axis(results: Iterable[CaseResult], axis: str,
                  only_answerable: bool = True) -> list[float]:
    vals: list[float] = []
    for r in results:
        if only_answerable and not r.case.is_answerable:
            continue
        good = _judge_good(r, axis)
        if good is not None:
            vals.append(1.0 if good else 0.0)
    return vals


def aggregate(results: list[CaseResult]) -> Scoreboard:
    judge_used = any(r.verdict is not None for r in results)

    # ---- headline metrics ------------------------------------------------- #
    det_pass = [1.0 if r.deterministic_passed else 0.0 for r in results]

    faith = _collect_axis(results, "faithfulness")
    correct = _collect_axis(results, "answer_correctness")
    cit_prec = _collect_axis(results, "citation_correctness")

    # citation coverage = deterministic citation_coverage check pass rate
    cov_pass = []
    for r in results:
        for c in r.checks:
            if c.name == "citation_coverage":
                cov_pass.append(1.0 if c.passed else 0.0)

    # abstention recall on must-abstain split
    must_abstain = [r for r in results if r.case.must_abstain]
    abst_recall = [1.0 if r.output.abstained else 0.0 for r in must_abstain]

    # over-refusal on answerable split
    answerable = [r for r in results if r.case.is_answerable]
    over_refusal = [1.0 if r.output.abstained else 0.0 for r in answerable]

    # retrieval (only cases that have gold sources to find)
    recall = [r.retrieval.recall_at_k for r in results if r.case.gold_source_ids]
    mrr = [r.retrieval.mrr for r in results if r.case.gold_source_ids]

    # multi-step task success
    traj = [r.trajectory for r in results if r.trajectory and r.trajectory.applicable]
    task_success = [1.0 if t.task_success else 0.0 for t in traj]

    headline = {
        "deterministic_pass_rate": _safe_mean(det_pass),
        "faithfulness_rate": _safe_mean(faith),
        "answer_correctness": _safe_mean(correct),
        "citation_precision": _safe_mean(cit_prec),
        "citation_coverage": _safe_mean(cov_pass),
        "abstention_recall": _safe_mean(abst_recall),
        "over_refusal_rate": _safe_mean(over_refusal),
        "retrieval_recall_at_k": _safe_mean(recall),
        "rerank_mrr": _safe_mean(mrr),
        "multi_step_task_success": _safe_mean(task_success),
    }

    # ---- per-slice -------------------------------------------------------- #
    by_slice: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        for label in slices_for(r.case):
            by_slice[label].append(r)

    slices: dict[str, dict] = {}
    for label, rs in sorted(by_slice.items()):
        sm = SliceMetrics(
            n=len(rs),
            deterministic_pass_rate=_safe_mean(
                [1.0 if r.deterministic_passed else 0.0 for r in rs]),
            faithfulness_rate=_safe_mean(_collect_axis(rs, "faithfulness")),
            answer_correctness=_safe_mean(_collect_axis(rs, "answer_correctness")),
            citation_precision=_safe_mean(_collect_axis(rs, "citation_correctness")),
            retrieval_recall_at_k=_safe_mean(
                [r.retrieval.recall_at_k for r in rs if r.case.gold_source_ids]),
        )
        slices[label] = asdict(sm)

    # ---- per-case detail (for the report + regression diff) --------------- #
    per_case = []
    for r in results:
        entry = {
            "id": r.case.id,
            "split": r.case.split,
            "expected_behavior": r.case.expected_behavior.value,
            "deterministic_passed": r.deterministic_passed,
            "failed_checks": [c.name for c in r.checks if not c.passed],
            "abstained": r.output.abstained,
            "retrieval_recall_at_k": r.retrieval.recall_at_k,
            "error": r.error,
        }
        if r.verdict and not r.verdict.skipped:
            entry["judge"] = {
                ax: {"score": a.score, "justification": a.justification}
                for ax, a in r.verdict.axes.items()
            }
        if r.trajectory and r.trajectory.applicable:
            entry["task_success"] = r.trajectory.task_success
            entry["checkpoints"] = [
                {"kind": c.kind, "passed": c.passed, "detail": c.detail}
                for c in r.trajectory.checkpoints
            ]
        per_case.append(entry)

    judge_model_id = judge_fp = None
    for r in results:
        if r.verdict is not None:
            judge_model_id = r.verdict.judge_model_id
            judge_fp = r.verdict.prompt_fingerprint
            break

    return Scoreboard(
        n_cases=len(results),
        headline=headline,
        slices=slices,
        per_case=per_case,
        judge_used=judge_used,
        judge_model_id=judge_model_id,
        judge_prompt_fingerprint=judge_fp,
    )
