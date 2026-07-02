from qaeval.adapter import FakeQAHub
from qaeval.judges.client import FakeJudgeClient, JudgeConfig
from qaeval.judges.model_judge import judge_case
from qaeval.retrieval import score_retrieval
from qaeval.schema import GoldenCase


def _case(d):
    return GoldenCase.from_dict(d)


def test_recall_at_k_perfect_when_gold_retrieved():
    case = _case({
        "id": "r1", "question": "gateway port number",
        "sources": [{"id": "s1", "text": "gateway port number is 8080"},
                    {"id": "s2", "text": "unrelated text about pools"}],
        "gold_answer": "8080", "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    })
    out = FakeQAHub().answer(case.view())
    score = score_retrieval(case, out, k=4)
    assert score.recall_at_k == 1.0
    assert score.mrr == 1.0


def test_must_abstain_retrieval_is_vacuously_perfect():
    case = _case({
        "id": "r2", "question": "qqq zzz nonexistent",
        "sources": [{"id": "s1", "text": "totally different content"}],
        "gold_answer": None, "gold_source_ids": [],
        "expected_behavior": "unanswerable_must_abstain",
    })
    out = FakeQAHub().answer(case.view())
    score = score_retrieval(case, out, k=4)
    assert score.recall_at_k == 1.0


def test_judge_scores_faithful_answer_high():
    case = _case({
        "id": "j1", "question": "what is the deposit",
        "sources": [{"id": "s1", "text": "the security deposit equals one month rent"}],
        "gold_answer": "one month rent", "gold_source_ids": ["s1"],
        "expected_behavior": "answerable",
    })
    out = FakeQAHub().answer(case.view())
    verdict = judge_case(case, out, FakeJudgeClient(JudgeConfig()))
    assert not verdict.skipped
    # the extractive answer is the snippet verbatim: fully entailed
    assert verdict.axes["faithfulness"].score == 2
    # verbose-but-right vs the short gold: the mechanical judge gives partial
    # credit, and full credit would be a smell (the hub cannot see the gold)
    assert verdict.axes["answer_correctness"].score >= 1
    # judge must quote a supporting span (anti-bias requirement)
    assert verdict.axes["faithfulness"].supporting_span


def test_judge_skips_abstained_case():
    case = _case({
        "id": "j2", "question": "qqq zzz nonexistent",
        "sources": [{"id": "s1", "text": "different content"}],
        "gold_answer": None, "gold_source_ids": [],
        "expected_behavior": "unanswerable_must_abstain",
    })
    out = FakeQAHub().answer(case.view())
    verdict = judge_case(case, out, FakeJudgeClient(JudgeConfig()))
    assert verdict.skipped


def test_judge_fingerprint_changes_with_config():
    a = FakeJudgeClient(JudgeConfig(model_id="x")).config.fingerprint("rubric")
    b = FakeJudgeClient(JudgeConfig(model_id="y")).config.fingerprint("rubric")
    assert a != b
