import pytest

from qaeval.schema import ExpectedBehavior, GoldenCase


def _base(**over):
    d = {
        "id": "c1",
        "question": "q?",
        "sources": [{"id": "s1", "text": "hello world"}],
        "gold_answer": "hello",
        "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    }
    d.update(over)
    return d


def test_valid_case_loads():
    c = GoldenCase.from_dict(_base())
    assert c.id == "c1"
    assert c.is_answerable
    assert not c.must_abstain


def test_must_abstain_with_gold_answer_rejected():
    with pytest.raises(ValueError):
        GoldenCase.from_dict(_base(expected_behavior="unanswerable_must_abstain",
                                   gold_answer="oops"))


def test_gold_source_id_must_exist():
    with pytest.raises(ValueError):
        GoldenCase.from_dict(_base(gold_source_ids=["nope"]))


def test_duplicate_snippet_ids_rejected():
    with pytest.raises(ValueError):
        GoldenCase.from_dict(_base(sources=[{"id": "s1", "text": "a"},
                                            {"id": "s1", "text": "b"}]))


def test_unknown_behavior_rejected():
    with pytest.raises(ValueError):
        GoldenCase.from_dict(_base(expected_behavior="banana"))
