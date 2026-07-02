"""
Multi-step trajectory scoring.

For multi-hop / aggregation questions we score the reasoning path, not just
the final string. Task success = end-state correct AND every required
checkpoint hit. This separates "got lucky on the answer" from "actually
reasoned correctly".

Checkpoints come from the golden case (see schema.Checkpoint):
  - retrieved_source  : the agent must have retrieved a specific snippet id
                        (e.g. the second-hop source).
  - aggregate_equals  : the agent's computed aggregate must match a
                        deterministically-known gold number (within tolerance).
  - answer_contains   : the normalized answer must contain a substring.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import Checkpoint, CheckpointKind, GoldenCase, SUTOutput


@dataclass(frozen=True)
class CheckpointResult:
    kind: str
    passed: bool
    detail: str


@dataclass
class TrajectoryResult:
    case_id: str
    checkpoints: list[CheckpointResult]
    end_state_correct: bool
    applicable: bool

    @property
    def all_checkpoints_hit(self) -> bool:
        return all(c.passed for c in self.checkpoints)

    @property
    def task_success(self) -> bool:
        # success requires the end state AND every checkpoint
        return self.end_state_correct and self.all_checkpoints_hit


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def _eval_checkpoint(cp: Checkpoint, case: GoldenCase, out: SUTOutput) -> CheckpointResult:
    if cp.kind is CheckpointKind.RETRIEVED_SOURCE:
        ok = str(cp.value) in out.retrieved_ids
        return CheckpointResult(cp.kind.value, ok,
                                f"required source {cp.value!r} "
                                f"{'in' if ok else 'NOT in'} retrieved {out.retrieved_ids}")
    if cp.kind is CheckpointKind.AGGREGATE_EQUALS:
        got = out.computed_aggregate
        if got is None:
            return CheckpointResult(cp.kind.value, False, "no computed_aggregate produced")
        ok = abs(float(got) - float(cp.value)) <= cp.tolerance
        return CheckpointResult(cp.kind.value, ok,
                                f"computed {got} vs gold {cp.value} (tol {cp.tolerance})")
    if cp.kind is CheckpointKind.ANSWER_CONTAINS:
        ok = _norm(str(cp.value)) in _norm(out.answer or "")
        return CheckpointResult(cp.kind.value, ok,
                                f"answer {'contains' if ok else 'missing'} {cp.value!r}")
    return CheckpointResult(cp.kind.value, False, "unknown checkpoint kind")  # pragma: no cover


def score_trajectory(
    case: GoldenCase, out: SUTOutput, end_state_correct: bool
) -> TrajectoryResult:
    """`end_state_correct` is supplied by the caller (typically derived from the
    judge's answer-correctness score on answerable cases, or the abstention
    check on must-abstain cases)."""
    results = [_eval_checkpoint(cp, case, out) for cp in case.checkpoints]
    return TrajectoryResult(
        case_id=case.id,
        checkpoints=results,
        end_state_correct=end_state_correct,
        applicable=bool(case.checkpoints),
    )
