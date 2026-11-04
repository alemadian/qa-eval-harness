"""Regression tests for issues surfaced in cross-model review."""
import pytest
from pathlib import Path

from qaeval.adapter import SystemAdapter
from qaeval.cli import main
from qaeval.deterministic import check_citation_coverage, check_grounding_isolation
from qaeval.drift import detect_drift
from qaeval.gating import evaluate_gate
from qaeval.judges.client import FakeJudgeClient, JudgeConfig
from qaeval.judges.model_judge import judge_case
from qaeval.metrics import aggregate
from qaeval.runner import run_suite
from qaeval.schema import Citation, GoldenCase, SUTOutput

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = str(ROOT / "data" / "golden")


def _case(d):
    return GoldenCase.from_dict(d)


class CrashingAdapter(SystemAdapter):
    name = "crashing"
    def answer(self, case):
        raise RuntimeError("boom")


def test_adapter_crash_is_a_deterministic_failure():
    case = _case({
        "id": "x", "question": "q", "sources": [{"id": "s1", "text": "t"}],
        "gold_answer": "t", "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    })
    results = run_suite(CrashingAdapter(), [case], judge=None)
    sb = aggregate(results)
    assert sb.headline["deterministic_pass_rate"] == 0.0
    # and the gate with no baseline must NOT pass on a crash
    gate = evaluate_gate(sb, baseline=None)
    assert not gate.passed


def test_answerable_case_without_gold_answer_rejected():
    with pytest.raises(ValueError):
        _case({
            "id": "x", "question": "q", "sources": [{"id": "s1", "text": "t"}],
            "gold_answer": None, "gold_source_ids": ["s1"],
            "expected_behavior": "answerable",
        })


def test_answerable_case_without_gold_sources_rejected():
    with pytest.raises(ValueError):
        _case({
            "id": "x", "question": "q", "sources": [{"id": "s1", "text": "t"}],
            "gold_answer": "t", "gold_source_ids": [],
            "expected_behavior": "answerable",
        })


def test_citation_correctness_uses_weakest_pair():
    # one good citation, one wrong-pointer citation -> axis must be dragged down
    case = _case({
        "id": "x", "question": "what is the deposit and the rent",
        "sources": [
            {"id": "s1", "text": "the security deposit equals one month rent"},
            {"id": "s2", "text": "the swimming pool is open until nine pm"},
        ],
        "gold_answer": "deposit is one month rent",
        "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    })
    out = SUTOutput(
        answer="The deposit equals one month rent.",
        citations=[
            Citation("s1", "deposit equals one month rent"),   # correct
            Citation("s2", "deposit equals one month rent"),   # wrong pointer
        ],
        retrieved_ids=["s1", "s2"],
        abstained=False, model_was_called=True,
        prompt_to_model="q",
    )
    v = judge_case(case, out, FakeJudgeClient(JudgeConfig()))
    assert v.axes["citation_correctness"].score < 2


def test_citation_coverage_per_claim():
    # two load-bearing claims, citation only covers the first -> fail
    out = SUTOutput(
        answer="The deposit is one month rent. Parking costs forty dollars monthly.",
        citations=[Citation("s1", "the deposit is one month rent")],
        retrieved_ids=["s1"],
        abstained=False, model_was_called=True,
    )
    case = _case({
        "id": "x", "question": "deposit and parking",
        "sources": [{"id": "s1", "text": "the deposit is one month rent"}],
        "gold_answer": "deposit is one month rent",
        "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    })
    res = check_citation_coverage(case, out)
    assert not res.passed


def test_grounding_isolation_requires_snippet_text_not_just_id():
    # the prompt names the snippet id but omits its actual passage content;
    # the hardened check must FAIL (id-present is not sufficient proof).
    case = _case({
        "id": "x", "question": "what is the deposit",
        "sources": [{"id": "s1", "text": "the security deposit equals one month rent"}],
        "gold_answer": "one month rent", "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    })
    out = SUTOutput(
        answer="The deposit equals one month rent.",
        citations=[Citation("s1", "the deposit equals one month rent")],
        retrieved_ids=["s1"],
        abstained=False, model_was_called=True,
        prompt_to_model="QUESTION: what is the deposit\nSOURCES:\n[s1]",  # id only, no text
    )
    res = check_grounding_isolation(case, out)
    assert not res.passed


def test_drift_does_not_page_on_improvement_of_good_metric():
    history = [{"faithfulness_rate": 0.80} for _ in range(7)]
    alerts = detect_drift(history, {"faithfulness_rate": 0.95})  # improved
    assert not alerts


def test_drift_two_sided_metric_pages_either_way():
    history = [{"over_refusal_rate": 0.05} for _ in range(7)]
    up = detect_drift(history, {"over_refusal_rate": 0.30})
    assert any(a.metric == "over_refusal_rate" for a in up)


def test_gate_missing_baseline_file_fails_hard(tmp_path):
    missing = str(tmp_path / "nope.json")
    with pytest.raises(SystemExit):
        main(["gate", "--data", GOLDEN, "--baseline", missing, "--no-judge"])


# --------------------------------------------------------------------------- #
# Regressions from the 2nd cross-model review (pre-publication hardening)      #
# --------------------------------------------------------------------------- #
from qaeval.dataset import load_dir
from qaeval.adapter import FakeQAHub
def test_adapter_receives_no_gold_labels():
    # the SUT boundary: a CaseView must not carry the answer key
    case = _case({
        "id": "x", "question": "q", "sources": [{"id": "s1", "text": "t"}],
        "gold_answer": "t", "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    })
    view = case.view()
    for label in ("gold_answer", "gold_source_ids", "expected_behavior", "checkpoints"):
        assert not hasattr(view, label)
    # the golden id is label-bearing ("abstain-0006" names the behavior), so
    # the view's id must be opaque
    assert view.id != case.id
    assert case.id not in view.id


def test_gate_blocks_when_answerable_case_starts_abstaining():
    # over-refusal is a regression even though every deterministic check
    # stays green and the judge skips the abstained case
    cases = load_dir(GOLDEN)
    sb = aggregate(run_suite(FakeQAHub(), cases, judge=None))
    baseline = sb.to_dict()

    class RefusingHub(FakeQAHub):
        def answer(self, case):
            out = super().answer(case)
            from qaeval.schema import SUTOutput
            return SUTOutput(answer=None, citations=[], retrieved_ids=out.retrieved_ids,
                             abstained=True, model_was_called=False)

    sb2 = aggregate(run_suite(RefusingHub(), cases, judge=None))
    gate = evaluate_gate(sb2, baseline)
    assert not gate.passed
    assert any("over_refusal_rate rose" in f.message for f in gate.findings) \
        or any("previously-passing" in f.message for f in gate.findings)


def test_new_case_that_wrongly_abstains_does_not_pass():
    from qaeval.gating import _case_passed
    entry = {"id": "n1", "expected_behavior": "answerable", "abstained": True,
             "failed_checks": [], "error": None}
    assert not _case_passed(entry)


def test_failed_trajectory_case_does_not_pass():
    from qaeval.gating import _case_passed
    entry = {"id": "n2", "expected_behavior": "answerable", "abstained": False,
             "failed_checks": [], "error": None, "task_success": False}
    assert not _case_passed(entry)


def test_unknown_split_rejected():
    with pytest.raises(ValueError):
        _case({
            "id": "x", "question": "q", "sources": [{"id": "s1", "text": "t"}],
            "gold_answer": "t", "gold_source_ids": ["s1"],
            "expected_behavior": "answerable", "split": "frozn",
        })


def test_calibration_requires_every_axis_to_clear_the_bar():
    from qaeval.judges.calibration import AxisAgreement, CalibrationReport
    rep = CalibrationReport(
        per_axis={
            "answer_correctness": AxisAgreement("answer_correctness", 5, 1.0, 1.0, 0.0),
            "faithfulness": AxisAgreement("faithfulness", 5, 0.4, 1.0, 0.6),
        },
        overall_exact=0.7, n_labels=10,
    )
    assert not rep.passes(0.7)   # overall clears, faithfulness does not


def test_scoreboard_records_judge_identity():
    cases = load_dir(GOLDEN)
    sb = aggregate(run_suite(FakeQAHub(), cases, judge=FakeJudgeClient(JudgeConfig())))
    assert sb.judge_model_id == "fake-judge-v1"
    assert sb.judge_prompt_fingerprint
    assert sb.to_dict()["judge_model_id"] == "fake-judge-v1"


# --------------------------------------------------------------------------- #
# Regressions from the 2026-11 pre-release review                              #
# --------------------------------------------------------------------------- #
def test_judge_spec_without_factory_fails_cleanly():
    # --judge gets the same clean 'module:factory' error as --adapter, not an
    # AttributeError about an empty attribute name
    with pytest.raises(SystemExit, match="module:factory"):
        main(["run", "--data", GOLDEN, "--judge", "qaeval.judges.client"])


def test_wrong_typed_golden_line_reports_file_and_line(tmp_path):
    # a wrong-typed field or a non-object line is a malformed line, so it must
    # raise with the file and line number like every other load error
    import json
    from qaeval.dataset import load_jsonl
    good = {"id": "c1", "question": "q", "sources": [{"id": "s1", "text": "t"}],
            "gold_answer": "t", "gold_source_ids": ["s1"],
            "expected_behavior": "answerable"}
    bad_field = tmp_path / "bad_field.jsonl"
    bad_field.write_text(json.dumps(good) + "\n"
                         + json.dumps({**good, "id": "c2", "gold_source_ids": 5}) + "\n")
    with pytest.raises(ValueError, match=r"bad_field\.jsonl:2:"):
        load_jsonl(bad_field)
    not_object = tmp_path / "not_object.jsonl"
    not_object.write_text("5\n")
    with pytest.raises(ValueError, match=r"not_object\.jsonl:1:"):
        load_jsonl(not_object)


def test_gate_missing_baseline_fails_before_running_the_suite(tmp_path, monkeypatch):
    # the missing-baseline exit must come before any adapter or judge call, so
    # a typo'd --baseline path cannot spend a paid judge's budget first
    import qaeval.cli as cli

    def suite_must_not_run(*args, **kwargs):
        raise AssertionError("run_suite called before the baseline check")

    monkeypatch.setattr(cli, "run_suite", suite_must_not_run)
    with pytest.raises(SystemExit, match="not found"):
        main(["gate", "--data", GOLDEN, "--baseline", str(tmp_path / "nope.json")])
