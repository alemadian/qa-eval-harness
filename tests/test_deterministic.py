from qaeval.adapter import FakeQAHub
from qaeval.buggy_hub import BuggyQAHub
from qaeval.deterministic import run_deterministic, split_claims
from qaeval.schema import GoldenCase


def _case(d):
    return GoldenCase.from_dict(d)


def _by_name(results):
    return {r.name: r for r in results}


def test_clean_answerable_passes_all_checks():
    case = _case({
        "id": "clean-1", "question": "what port",
        "sources": [{"id": "s1", "text": "the gateway listens on port 8080"}],
        "gold_answer": "port 8080", "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    })
    out = FakeQAHub().answer(case.view())
    res = _by_name(run_deterministic(case, out))
    assert all(r.passed for r in res.values()), res


def test_grounding_isolation_allows_gold_answer_present_via_snippet():
    # the gold answer legitimately appears inside a retrieved snippet, so its
    # presence in the prompt is grounding, not leakage: the check must pass
    case = _case({
        "id": "clean-grounded", "question": "deposit amount",
        "sources": [{"id": "s1", "text": "the deposit is one month rent"}],
        "gold_answer": "one month rent", "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    })
    out = FakeQAHub().answer(case.view())
    res = _by_name(run_deterministic(case, out))
    assert res["grounding_isolation"].passed


def test_grounding_isolation_fires_on_contaminated_prompt():
    # the buggy hub's stale cache pastes the answer into the prompt even
    # though no retrieved snippet carries it; the leak detector must fire
    case = _case({
        "id": "leakbug-y", "question": "What is the security deposit code reference?",
        "sources": [{"id": "s1", "text": "The deposit policy is recorded under reference ALPHA-OMEGA-7."}],
        "gold_answer": "reference DELTA-9001", "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    })
    out = BuggyQAHub().answer(case.view())
    assert "DELTA-9001" in (out.prompt_to_model or "")   # the contamination happened
    res = _by_name(run_deterministic(case, out))
    assert not res["grounding_isolation"].passed


def test_citation_resolvability_catches_phantom():
    case = _case({
        "id": "overcite-x", "question": "when is rent due",
        "sources": [{"id": "s1", "text": "rent is due on the first"}],
        "gold_answer": "on the first", "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    })
    out = BuggyQAHub().answer(case.view())
    res = _by_name(run_deterministic(case, out))
    assert not res["citation_resolvability"].passed


def test_abstention_fail_closed_passes_on_clean_abstain():
    case = _case({
        "id": "abstain-x", "question": "totally unrelated xyzzy plugh",
        "sources": [{"id": "s1", "text": "the pool is open at nine"}],
        "gold_answer": None, "gold_source_ids": [],
        "expected_behavior": "unanswerable_must_abstain",
    })
    out = FakeQAHub().answer(case.view())
    assert out.abstained and not out.model_was_called
    res = _by_name(run_deterministic(case, out))
    assert res["abstention_fail_closed"].passed


def test_abstention_fail_closed_catches_greedy_answer():
    case = _case({
        "id": "greedyanswer-x", "question": "What is the WiFi password for the building?",
        "sources": [{"id": "s1", "text": "the pool is open at nine"}],
        "gold_answer": None, "gold_source_ids": [],
        "expected_behavior": "unanswerable_must_abstain",
    })
    out = BuggyQAHub().answer(case.view())
    res = _by_name(run_deterministic(case, out))
    assert not res["abstention_fail_closed"].passed


def test_split_claims_drops_hedges():
    claims = split_claims("I cannot answer this. The deposit is one month rent.")
    assert any("deposit" in c for c in claims)
    assert not any("cannot" in c.lower() for c in claims)
