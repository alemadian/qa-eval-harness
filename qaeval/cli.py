"""
Small CLI for the QA-hub eval harness.

Commands
--------
  run         run the suite, print summary, optionally write report + scoreboard
  gate        run the suite and exit non-zero if the CI gate blocks
  baseline    run the suite and save the scoreboard as the new green baseline
  drift       run the frozen split, append to the time series, alarm on drift
  calibrate   run the judge against the operator's hand labels, report agreement

The adapter and judge default to the in-process fakes so every command runs
out of the box. Point `--adapter` at your own SystemAdapter factory to test a
real system (module:function returning a SystemAdapter).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from .adapter import FakeQAHub, SystemAdapter
from .dataset import filter_cases, load_dir
from .drift import run_drift_check
from .gating import evaluate_gate, load_baseline, save_baseline
from .judges.calibration import calibrate, load_human_labels
from .judges.client import FakeJudgeClient, JudgeClient, JudgeConfig
from .metrics import aggregate
from .report import console_summary, markdown_report
from .runner import run_suite
from .schema import ExpectedBehavior

DEFAULT_DATA = str(Path(__file__).resolve().parent.parent / "data" / "golden")
DEFAULT_CALIB = str(Path(__file__).resolve().parent.parent / "data" / "calibration" / "human_labels.jsonl")


# --------------------------------------------------------------------------- #
# Factory resolution                                                           #
# --------------------------------------------------------------------------- #
def _load_adapter(spec: str | None) -> SystemAdapter:
    if not spec:
        return FakeQAHub()
    mod_name, _, fn_name = spec.partition(":")
    if not fn_name:
        raise SystemExit(f"--adapter must be 'module:factory', got {spec!r}")
    factory = getattr(importlib.import_module(mod_name), fn_name)
    obj = factory()
    if not isinstance(obj, SystemAdapter):
        raise SystemExit(f"{spec} did not return a SystemAdapter")
    return obj


def _load_judge(spec: str | None, enabled: bool) -> JudgeClient | None:
    if not enabled:
        return None
    if not spec:
        return FakeJudgeClient(JudgeConfig())
    mod_name, _, fn_name = spec.partition(":")
    if not fn_name:
        raise SystemExit(f"--judge must be 'module:factory', got {spec!r}")
    factory = getattr(importlib.import_module(mod_name), fn_name)
    obj = factory()
    if not isinstance(obj, JudgeClient):
        raise SystemExit(f"{spec} did not return a JudgeClient")
    return obj


def _load_cases(args):
    cases = load_dir(args.data)
    if getattr(args, "split", None):
        cases = filter_cases(cases, split=args.split)
    if not cases:
        raise SystemExit(f"no cases loaded from {args.data}")
    return cases


# --------------------------------------------------------------------------- #
# Commands                                                                      #
# --------------------------------------------------------------------------- #
def cmd_run(args) -> int:
    cases = _load_cases(args)
    adapter = _load_adapter(args.adapter)
    judge = _load_judge(args.judge, enabled=not args.no_judge)
    results = run_suite(adapter, cases, judge=judge, recall_k=args.k)
    sb = aggregate(results)
    baseline = load_baseline(args.baseline) if args.baseline else None
    gate = evaluate_gate(sb, baseline) if args.baseline else None
    print(console_summary(sb, gate))
    if args.report:
        Path(args.report).write_text(markdown_report(sb, gate, baseline), encoding="utf-8")
        print(f"\nwrote report -> {args.report}")
    if args.out:
        Path(args.out).write_text(json.dumps(sb.to_dict(), indent=2), encoding="utf-8")
        print(f"wrote scoreboard -> {args.out}")
    return 0


def cmd_gate(args) -> int:
    # `gate` requires a baseline; a missing file must fail hard rather than
    # silently skip Tier 2 and let a regression slip through. Checked before
    # the suite runs, so a bad path costs no adapter or judge calls.
    if not Path(args.baseline).exists():
        raise SystemExit(
            f"gate: baseline {args.baseline!r} not found. Create one with "
            f"`qaeval baseline --out {args.baseline}` on a known-green commit."
        )
    cases = _load_cases(args)
    adapter = _load_adapter(args.adapter)
    judge = _load_judge(args.judge, enabled=not args.no_judge)
    results = run_suite(adapter, cases, judge=judge, recall_k=args.k)
    sb = aggregate(results)
    baseline = load_baseline(args.baseline)
    gate = evaluate_gate(sb, baseline)
    print(console_summary(sb, gate))
    if args.report:
        Path(args.report).write_text(markdown_report(sb, gate, baseline), encoding="utf-8")
        print(f"\nwrote report -> {args.report}")
    return 0 if gate.passed else 1


def cmd_baseline(args) -> int:
    cases = _load_cases(args)
    adapter = _load_adapter(args.adapter)
    judge = _load_judge(args.judge, enabled=not args.no_judge)
    results = run_suite(adapter, cases, judge=judge, recall_k=args.k)
    sb = aggregate(results)
    save_baseline(sb, args.out)
    print(console_summary(sb))
    print(f"\nsaved baseline -> {args.out}")
    return 0


def cmd_drift(args) -> int:
    cases = filter_cases(load_dir(args.data), split="frozen")
    if not cases:
        raise SystemExit("no frozen-split cases found for drift check")
    adapter = _load_adapter(args.adapter)
    judge = _load_judge(args.judge, enabled=not args.no_judge)
    results = run_suite(adapter, cases, judge=judge, recall_k=args.k)
    sb = aggregate(results)

    alerts: list[str] = []
    notify = (lambda m: (alerts.append(m), print("ALERT:", m))) if not args.quiet else alerts.append
    fired = run_drift_check(sb, args.timeseries, window=args.window, notify=notify)
    print(console_summary(sb))
    print(f"\ndrift alerts: {len(fired)}")
    return 0


def cmd_calibrate(args) -> int:
    cases = _load_cases(args)
    adapter = _load_adapter(args.adapter)
    judge = _load_judge(args.judge, enabled=True)
    results = run_suite(adapter, cases, judge=None)  # outputs only; judge runs in calibrate
    cases_by_id = {r.case.id: r.case for r in results}
    outputs_by_id = {r.case.id: r.output for r in results}
    labels = load_human_labels(args.labels)
    if not labels:
        raise SystemExit(f"no human labels found at {args.labels}")
    rep = calibrate(cases_by_id, outputs_by_id, labels, judge, min_exact=args.min_exact)
    print(f"judge-vs-human calibration  (n={rep.n_labels})")
    print(f"  overall exact agreement: {rep.overall_exact:.3f} "
          f"(min required {args.min_exact:.3f}, applied per axis) -> "
          f"{'TRUSTED' if rep.passes(args.min_exact) else 'RETUNE JUDGE'}")
    for axis, a in rep.per_axis.items():
        mark = "ok" if a.exact_agreement >= args.min_exact else "BELOW BAR"
        print(f"  {axis:<22} exact={a.exact_agreement:.3f} "
              f"within1={a.within_one:.3f} mae={a.mean_abs_error:.3f} (n={a.n}) [{mark}]")
    return 0 if rep.passes(args.min_exact) else 2


# --------------------------------------------------------------------------- #
# Arg parsing                                                                   #
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qaeval", description="QA-hub eval harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--data", default=DEFAULT_DATA, help="golden dataset dir or file")
        sp.add_argument("--adapter", default=None, help="module:factory -> SystemAdapter")
        sp.add_argument("--judge", default=None, help="module:factory -> JudgeClient")
        sp.add_argument("--no-judge", action="store_true", help="skip the model judge")
        sp.add_argument("-k", type=int, default=4, help="recall@k cutoff")

    sp = sub.add_parser("run", help="run the suite and print a summary")
    common(sp); sp.add_argument("--split"); sp.add_argument("--baseline")
    sp.add_argument("--report"); sp.add_argument("--out")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("gate", help="run the suite, exit non-zero if gate blocks")
    common(sp); sp.add_argument("--split")
    sp.add_argument("--baseline", required=True); sp.add_argument("--report")
    sp.set_defaults(func=cmd_gate)

    sp = sub.add_parser("baseline", help="run the suite and save a green baseline")
    common(sp); sp.add_argument("--split")
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=cmd_baseline)

    sp = sub.add_parser("drift", help="run frozen split, log time series, alarm on drift")
    common(sp)
    sp.add_argument("--timeseries", required=True)
    sp.add_argument("--window", type=int, default=7)
    sp.add_argument("--quiet", action="store_true")
    sp.set_defaults(func=cmd_drift)

    sp = sub.add_parser("calibrate", help="judge-vs-human agreement on labeled subset")
    common(sp); sp.add_argument("--split")
    sp.add_argument("--labels", default=DEFAULT_CALIB)
    sp.add_argument("--min-exact", type=float, default=0.7)
    sp.set_defaults(func=cmd_calibrate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
