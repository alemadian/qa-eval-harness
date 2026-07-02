from qaeval.adapter import FakeQAHub
from qaeval.dataset import load_dir
from qaeval.drift import detect_drift
from qaeval.gating import evaluate_gate
from qaeval.judges.client import FakeJudgeClient, JudgeConfig
from qaeval.metrics import aggregate
from qaeval.runner import run_suite
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "data" / "golden"
BUGGY = ROOT / "data" / "golden_buggy"


def _run(path, judge=True):
    cases = load_dir(path)
    jc = FakeJudgeClient(JudgeConfig()) if judge else None
    return aggregate(run_suite(FakeQAHub(), cases, judge=jc))


def test_clean_suite_deterministic_green():
    sb = _run(GOLDEN)
    assert sb.headline["deterministic_pass_rate"] == 1.0


def test_buggy_suite_fails_tier1():
    sb = _run(BUGGY)
    gate = evaluate_gate(sb, baseline=None)
    # Tier 1 blocks because injected bugs break deterministic checks
    assert not gate.passed


def test_gate_passes_with_matching_baseline():
    sb = _run(GOLDEN)
    baseline = sb.to_dict()
    gate = evaluate_gate(sb, baseline)
    assert gate.passed


def test_gate_blocks_on_metric_drop():
    sb = _run(GOLDEN)
    baseline = sb.to_dict()
    # pretend baseline had higher faithfulness than current
    baseline["headline"]["faithfulness_rate"] = (sb.headline["faithfulness_rate"] or 0) + 0.5
    gate = evaluate_gate(sb, baseline)
    assert not gate.passed
    assert any("faithfulness_rate dropped" in f.message for f in gate.findings)


def test_gate_blocks_on_single_case_regression():
    # judge-free so every case starts green; the corruption is the regression
    sb = _run(GOLDEN, judge=False)
    baseline = sb.to_dict()
    # mark one baseline case as previously passing while it now... still passes,
    # so force a regression by corrupting the current entry instead:
    sb.per_case[0]["failed_checks"] = ["grounding_isolation"]
    gate = evaluate_gate(sb, baseline)
    assert not gate.passed


def test_drift_detects_score_drop():
    history = [{"faithfulness_rate": 0.95} for _ in range(7)]
    alerts = detect_drift(history, {"faithfulness_rate": 0.80})
    assert any(a.metric == "faithfulness_rate" for a in alerts)


def test_drift_silent_within_band():
    history = [{"faithfulness_rate": 0.95} for _ in range(7)]
    alerts = detect_drift(history, {"faithfulness_rate": 0.94})
    assert not alerts
