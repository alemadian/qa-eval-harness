"""
Report / scoreboard artifact.

Renders a Scoreboard (and optionally a GateResult) as:
  - a compact console summary,
  - a Markdown report suitable for a CI build artifact and a PR comment.

The Markdown deliberately leads with the headline numbers and the gate
verdict, then per-slice, then the failing cases with the judge's one-line
justifications, so a reviewer (or an interviewer) sees exactly what the
harness concluded and why.
"""

from __future__ import annotations

from typing import Optional

from .gating import GateResult
from .metrics import Scoreboard

_HEADLINE_ORDER = [
    "deterministic_pass_rate",
    "faithfulness_rate",
    "answer_correctness",
    "citation_precision",
    "citation_coverage",
    "abstention_recall",
    "over_refusal_rate",
    "retrieval_recall_at_k",
    "rerank_mrr",
    "multi_step_task_success",
]


def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:6.3f}"


def console_summary(sb: Scoreboard, gate: Optional[GateResult] = None) -> str:
    lines = [f"Cases: {sb.n_cases}   judge: {'on' if sb.judge_used else 'off'}", ""]
    for k in _HEADLINE_ORDER:
        lines.append(f"  {k:<26} {_fmt(sb.headline.get(k))}")
    if gate is not None:
        lines.append("")
        lines.append(f"GATE: {'PASS' if gate.passed else 'BLOCK'}")
        for f in gate.findings:
            mark = "x" if f.severity == "block" else "-"
            lines.append(f"  [{mark}] {f.message}")
    return "\n".join(lines)


def markdown_report(sb: Scoreboard, gate: Optional[GateResult] = None,
                    baseline: Optional[dict] = None) -> str:
    md: list[str] = []
    verdict = "n/a" if gate is None else ("PASS" if gate.passed else "BLOCK")
    md.append(f"## QA-hub eval report")
    md.append(f"**Gate: {verdict}**  -  {sb.n_cases} cases  -  "
              f"judge {'on' if sb.judge_used else 'off'}")
    md.append("")

    # headline table with delta vs baseline
    base_head = (baseline or {}).get("headline", {})
    md.append("| metric | value | vs baseline |")
    md.append("|---|---|---|")
    for k in _HEADLINE_ORDER:
        cur = sb.headline.get(k)
        old = base_head.get(k)
        if cur is None:
            val = "n/a"
            delta = ""
        else:
            val = f"{cur:.3f}"
            delta = "" if old is None else f"{cur - old:+.3f}"
        md.append(f"| {k} | {val} | {delta} |")
    md.append("")

    if gate is not None:
        md.append("### Gate findings")
        for f in gate.findings:
            icon = "BLOCK" if f.severity == "block" else "ok"
            md.append(f"- **{icon}** {f.message}")
        md.append("")

    # failing cases with justifications
    failing = [c for c in sb.per_case if c["failed_checks"] or c.get("error")
               or _has_low_judge(c)]
    if failing:
        md.append("### Failing / low-scoring cases")
        for c in failing[:50]:
            bits = [f"`{c['id']}` ({c['expected_behavior']})"]
            if c.get("error"):
                bits.append(f"error: {c['error']}")
            if c["failed_checks"]:
                bits.append(f"failed checks: {', '.join(c['failed_checks'])}")
            judge = c.get("judge", {})
            for ax, a in judge.items():
                if a["score"] < 2:
                    bits.append(f"{ax}={a['score']} ({a['justification']})")
            md.append("- " + " - ".join(bits))
        md.append("")

    # per-slice
    md.append("### Per-slice (deterministic pass / faithfulness / recall@k)")
    md.append("| slice | n | det | faith | recall@k |")
    md.append("|---|---|---|---|---|")
    for label, s in sb.slices.items():
        md.append(f"| {label} | {s['n']} | "
                  f"{_md_fmt(s['deterministic_pass_rate'])} | "
                  f"{_md_fmt(s['faithfulness_rate'])} | "
                  f"{_md_fmt(s['retrieval_recall_at_k'])} |")
    return "\n".join(md)


def _md_fmt(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.2f}"


def _has_low_judge(case_entry: dict) -> bool:
    judge = case_entry.get("judge", {})
    return any(a["score"] < 2 for a in judge.values())
