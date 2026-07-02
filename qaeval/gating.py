"""
CI regression gate.

The merge gate is layered:

  Tier 1 (hard, absolute): every deterministic check must be 100% green. Any
          adapter error or any failed deterministic check blocks the merge,
          full stop.

  Tier 2 (delta vs baseline): judge metrics are gated on movement against the
          last green baseline on main, not an absolute floor. A PR may not
          drop faithfulness, citation precision, or abstention recall by more
          than a small tolerance. AND no single previously-passing golden case
          may regress to failing (no silently trading one case for another).
          New cases added in a PR must pass.

The judge runs at temperature 0 / fixed seed so the comparison is
apples-to-apples (enforced by JudgeConfig, recorded in the baseline).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .metrics import Scoreboard
from .runner import CaseResult

# default per-axis tolerances (a PR may drop a metric by at most this much)
DEFAULT_TOLERANCES = {
    "faithfulness_rate": 0.01,
    "citation_precision": 0.01,
    "abstention_recall": 0.0,        # never allowed to drop
    "answer_correctness": 0.02,
    "retrieval_recall_at_k": 0.02,
}


@dataclass
class GateFinding:
    severity: str   # "block" | "warn"
    message: str


@dataclass
class GateResult:
    passed: bool
    findings: list[GateFinding] = field(default_factory=list)

    def add(self, severity: str, message: str) -> None:
        self.findings.append(GateFinding(severity, message))
        if severity == "block":
            self.passed = False


def _case_passed(entry: dict) -> bool:
    """A case 'passes' if it has no error, no failed deterministic checks, and
    (when judged) full faithfulness + correctness, or correct abstention."""
    if entry.get("error"):
        return False
    if entry.get("failed_checks"):
        return False
    judge = entry.get("judge")
    if judge:
        for axis in ("faithfulness", "answer_correctness", "citation_correctness"):
            a = judge.get(axis)
            if a is not None and a["score"] < 2:
                return False
    return True


def evaluate_gate(
    scoreboard: Scoreboard,
    baseline: Optional[dict],
    *,
    tolerances: dict[str, float] | None = None,
) -> GateResult:
    tol = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    result = GateResult(passed=True)

    # ---------- Tier 1: deterministic checks must be 100% green ----------- #
    det = scoreboard.headline.get("deterministic_pass_rate")
    if det is None or det < 1.0:
        failing = [c["id"] for c in scoreboard.per_case if c["failed_checks"] or c["error"]]
        result.add("block",
                   f"Tier 1 FAILED: deterministic checks not 100% green "
                   f"({det if det is not None else 0:.3f}). Offending cases: {failing}")
    else:
        result.add("warn", "Tier 1 OK: all deterministic checks green.")

    if baseline is None:
        result.add("warn", "No baseline supplied; Tier 2 delta checks skipped "
                           "(treating this run as the new baseline candidate).")
        return result

    base_head = baseline.get("headline", {})
    base_cases = {c["id"]: c for c in baseline.get("per_case", [])}

    # ---------- Tier 2a: per-axis delta vs baseline ----------------------- #
    for metric, allowed_drop in tol.items():
        cur = scoreboard.headline.get(metric)
        old = base_head.get(metric)
        if cur is None or old is None:
            continue
        delta = cur - old
        if delta < -allowed_drop:
            result.add("block",
                       f"Tier 2 FAILED: {metric} dropped {delta:+.3f} "
                       f"(baseline {old:.3f} -> {cur:.3f}, tolerance {allowed_drop:.3f}).")
        elif delta < 0:
            result.add("warn", f"{metric} dipped {delta:+.3f} (within tolerance).")

    # ---------- Tier 2b: no previously-passing case may regress ----------- #
    regressions = []
    new_failures = []
    for entry in scoreboard.per_case:
        cid = entry["id"]
        now_ok = _case_passed(entry)
        if cid in base_cases:
            was_ok = _case_passed(base_cases[cid])
            if was_ok and not now_ok:
                regressions.append(cid)
        else:
            # new case added in this PR must pass
            if not now_ok:
                new_failures.append(cid)

    if regressions:
        result.add("block",
                   f"Tier 2 FAILED: previously-passing case(s) now failing: {regressions}")
    if new_failures:
        result.add("block",
                   f"Tier 2 FAILED: new golden case(s) do not pass: {new_failures}")
    if not regressions and not new_failures:
        result.add("warn", "Tier 2 OK: no per-case regressions, all new cases pass.")

    return result


def load_baseline(path: str | Path) -> Optional[dict]:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_baseline(scoreboard: Scoreboard, path: str | Path) -> None:
    Path(path).write_text(json.dumps(scoreboard.to_dict(), indent=2), encoding="utf-8")
