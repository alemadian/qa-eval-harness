"""
Judge client abstraction.

The judge model is itself a pinned, version-controlled dependency that can
drift, so we (a) record the exact model id, prompt template hash, temperature
and seed used for every run, and (b) hide the transport behind an interface so
the harness logic never depends on a specific provider.

`JudgeClient.complete(system, user)` must return a JSON string. The judge
prompt asks for a strict JSON object; the parser in model_judge.py validates
it.

`FakeJudgeClient` is a deterministic, offline judge used for tests and the
out-of-the-box demo. It applies the same rubric *mechanically* (string
overlap + citation resolution) so the demo exercises the full judge pipeline
without a network call. A real client would subclass JudgeClient and call
your provider with temperature=0 and a fixed seed for apples-to-apples runs.
"""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class JudgeConfig:
    """Everything that must be pinned for judge reproducibility."""
    model_id: str = "fake-judge-v1"
    temperature: float = 0.0
    seed: int = 7
    prompt_version: str = "v1"

    def fingerprint(self, prompt_template: str) -> str:
        h = hashlib.sha256()
        h.update(self.model_id.encode())
        h.update(str(self.temperature).encode())
        h.update(str(self.seed).encode())
        h.update(self.prompt_version.encode())
        h.update(prompt_template.encode())
        return h.hexdigest()[:16]


class JudgeClient(ABC):
    config: JudgeConfig

    @abstractmethod
    def complete(self, system: str, user: str) -> str:  # pragma: no cover - interface
        """Return the judge's raw response (expected to be a JSON object)."""
        ...


_WORD = re.compile(r"[a-z0-9]+")


def _tok(s: str) -> set[str]:
    return set(_WORD.findall((s or "").lower()))


def _overlap(a: str, b: str) -> float:
    ta, tb = _tok(a), _tok(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class FakeJudgeClient(JudgeClient):
    """Deterministic offline judge.

    It reads a structured payload (embedded in the user message as JSON after a
    sentinel) and scores the three axes mechanically. This keeps the demo fully
    offline while still flowing through the exact same prompt-build / parse /
    aggregate path a real judge uses.
    """

    SENTINEL = "###PAYLOAD###"

    def __init__(self, config: JudgeConfig | None = None) -> None:
        self.config = config or JudgeConfig()

    def complete(self, system: str, user: str) -> str:
        payload = self._extract_payload(user)
        axis = payload["axis"]
        answer = payload.get("answer") or ""
        gold = payload.get("gold_answer") or ""
        snippet_text = payload.get("snippet_text") or ""
        claim = payload.get("claim") or ""

        if axis == "faithfulness":
            ov = _overlap(answer, snippet_text)
            score = 2 if ov >= 0.25 else (1 if ov >= 0.08 else 0)
            span = snippet_text[:120]
            just = f"answer/snippet token overlap {ov:.2f}"
        elif axis == "answer_correctness":
            ov = _overlap(answer, gold)
            score = 2 if ov >= 0.5 else (1 if ov >= 0.2 else 0)
            span = gold[:120]
            just = f"answer/gold token overlap {ov:.2f}"
        elif axis == "citation_correctness":
            ov = _overlap(claim, snippet_text)
            score = 2 if ov >= 0.2 else (1 if ov >= 0.05 else 0)
            span = snippet_text[:120]
            just = f"claim/cited-snippet overlap {ov:.2f}"
        else:  # pragma: no cover - guarded upstream
            raise ValueError(f"unknown axis {axis!r}")

        return json.dumps(
            {"score": score, "supporting_span": span, "justification": just}
        )

    def _extract_payload(self, user: str) -> dict:
        idx = user.find(self.SENTINEL)
        if idx < 0:
            raise ValueError("FakeJudgeClient expected an embedded payload")
        return json.loads(user[idx + len(self.SENTINEL):])
