"""
Skeletons for wiring a real system + a real judge into the harness.

Nothing here runs against a network by default - the bodies are stubs you
fill in. The shapes are what the CLI's --adapter / --judge flags expect:
zero-argument factories that return a SystemAdapter / JudgeClient.

    python -m qaeval.cli gate \
        --adapter examples.real_judge_adapter:make_adapter \
        --judge   examples.real_judge_adapter:make_judge \
        --baseline baseline.json
"""

from __future__ import annotations

import json

from qaeval import CaseView, Citation, SUTOutput, SystemAdapter
from qaeval.judges.client import JudgeClient, JudgeConfig


# --------------------------------------------------------------------------- #
# A real system adapter                                                        #
# --------------------------------------------------------------------------- #
class RealHubAdapter(SystemAdapter):
    name = "prod-qa-hub"

    def answer(self, case: CaseView) -> SUTOutput:
        # Call YOUR hub here. The CaseView carries only the question and the
        # frozen fixture (never the gold labels), and your hub MUST retrieve
        # over case.sources only, so the run is reproducible.
        #
        #   result = my_hub.answer(case.question, corpus=case.sources)
        #
        # Then map your result onto SUTOutput. The fail-closed accounting
        # fields (model_was_called, prompt_to_model) are what let the
        # deterministic layer prove no leakage and no spend-before-grounding.
        raise NotImplementedError("wire RealHubAdapter.answer to your hub")


def make_adapter() -> SystemAdapter:
    return RealHubAdapter()


# --------------------------------------------------------------------------- #
# A real judge client                                                          #
# --------------------------------------------------------------------------- #
class RealJudgeClient(JudgeClient):
    """Pin the model id, temperature=0 and a fixed seed so judge runs are
    apples-to-apples across PRs. Return the raw JSON string; model_judge.py
    parses and validates it."""

    def __init__(self) -> None:
        self.config = JudgeConfig(
            model_id="your-judge-model-id",   # version-controlled
            temperature=0.0,
            seed=7,
            prompt_version="v1",
        )

    def complete(self, system: str, user: str) -> str:
        # Call your provider with system+user, temperature 0, seed fixed.
        # The user message already contains the rubric and the span-quoting
        # instruction; a real model ignores the trailing FakeJudgeClient
        # sentinel/payload. Return the model's JSON object as a string, e.g.
        #
        #   resp = client.chat(model=self.config.model_id, temperature=0,
        #                      seed=self.config.seed,
        #                      messages=[{"role":"system","content":system},
        #                                {"role":"user","content":user}])
        #   return resp.text
        raise NotImplementedError("wire RealJudgeClient.complete to your provider")


def make_judge() -> JudgeClient:
    return RealJudgeClient()
