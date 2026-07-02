"""
Dataset and I/O schema for the QA-hub eval harness.

Everything is a plain dataclass with strict `from_dict` constructors so the
JSONL golden files are validated on load (a malformed case fails the build,
it does not silently skip). Strictness includes UNKNOWN fields: a typo'd
optional key is a load error, never a silently-dropped behavior. Keeping the
schema in one file means the golden dataset, the adapter contract, and the
judges all agree on field names.

(The SUT side, `SUTOutput.from_dict`, stays lenient by design: adapter
payloads may carry extra provider fields, and `raw` is the passthrough.)

Golden case layout (one JSON object per line in a .jsonl file)
--------------------------------------------------------------
{
  "id": "fin-multihop-0007",          # stable, unique, used in regression gate
  "split": "frozen" | "living",        # frozen never changes (drift baseline)
  "question": "....",
  "sources": [                         # FROZEN retrieval fixture for this case
     {"id": "s1", "source_type": "policy_pdf", "text": "...."},
     ...
  ],
  "gold_answer": "....",               # null when must-abstain
  "gold_source_ids": ["s1", "s4"],     # the snippets that legitimately support
  "expected_behavior": "answerable" | "partially_answerable"
                       | "unanswerable_must_abstain" | "conflicting_sources",
  "difficulty": "single_hop" | "multi_hop" | "aggregation",
  "adversarial": null | "out_of_corpus" | "time_sensitive" | "trap",
  "checkpoints": [                     # optional, for multi-step trajectory
     {"kind": "retrieved_source", "value": "s4"},
     {"kind": "aggregate_equals", "value": 3, "tolerance": 0.0}
  ],
  "notes": "...."                      # free text, e.g. the prod miss it came from
}
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# --------------------------------------------------------------------------- #
# Enums (closed vocabularies - an unknown value is a load error, by design)    #
# --------------------------------------------------------------------------- #
class ExpectedBehavior(str, Enum):
    ANSWERABLE = "answerable"
    PARTIALLY_ANSWERABLE = "partially_answerable"
    UNANSWERABLE_MUST_ABSTAIN = "unanswerable_must_abstain"
    CONFLICTING_SOURCES = "conflicting_sources"


class Difficulty(str, Enum):
    SINGLE_HOP = "single_hop"
    MULTI_HOP = "multi_hop"
    AGGREGATION = "aggregation"


class Adversarial(str, Enum):
    OUT_OF_CORPUS = "out_of_corpus"
    TIME_SENSITIVE = "time_sensitive"
    TRAP = "trap"


class CheckpointKind(str, Enum):
    # the agent must have retrieved this specific snippet id
    RETRIEVED_SOURCE = "retrieved_source"
    # a deterministically computable aggregate (count, sum, ...) must match
    AGGREGATE_EQUALS = "aggregate_equals"
    # the answer must contain this substring (normalized) - a coarse checkpoint
    ANSWER_CONTAINS = "answer_contains"


class Split(str, Enum):
    # frozen never changes: it is the drift baseline
    FROZEN = "frozen"
    # living grows by one permanent case per real production miss
    LIVING = "living"


def _require(d: dict, key: str) -> Any:
    if key not in d:
        raise ValueError(f"missing required field {key!r}")
    return d[key]


def _reject_unknown(d: dict, allowed: frozenset, record: str) -> None:
    """Strict loading cuts both ways: a case with a typo'd OPTIONAL key (say
    'adverserial') would otherwise load fine with the behavior silently
    dropped, which is exactly the kind of quiet failure this harness exists
    to prevent. Unknown fields are a load error, not a warning."""
    unknown = sorted(set(d) - allowed)
    if unknown:
        raise ValueError(
            f"{record}: unknown field(s) {unknown}; allowed: {sorted(allowed)}"
        )


_SNIPPET_KEYS = frozenset({"id", "text", "source_type"})
_CHECKPOINT_KEYS = frozenset({"kind", "value", "tolerance"})
_CASE_KEYS = frozenset({
    "id", "split", "question", "sources", "gold_answer", "gold_source_ids",
    "expected_behavior", "difficulty", "adversarial", "checkpoints", "notes",
})


# --------------------------------------------------------------------------- #
# Core records                                                                  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Snippet:
    """A single retrievable passage in the frozen fixture for a case."""
    id: str
    text: str
    source_type: str = "unknown"

    @staticmethod
    def from_dict(d: dict) -> "Snippet":
        _reject_unknown(d, _SNIPPET_KEYS, f"snippet {d.get('id')!r}")
        return Snippet(
            id=str(_require(d, "id")),
            text=str(_require(d, "text")),
            source_type=str(d.get("source_type", "unknown")),
        )


@dataclass(frozen=True)
class CaseView:
    """What the system under test is allowed to see: the question and the
    frozen fixture, nothing else.

    The runner hands adapters a CaseView, never the full GoldenCase, so the
    SUT structurally cannot read the gold answer, the gold source ids, or the
    expected behavior. Grounding has to come from retrieval because there is
    nothing else to copy from.

    `id` is an OPAQUE, stable token, not the golden case id. Readable ids
    like 'abstain-0006' name the expected behavior, which makes them a side
    channel; the SUT gets a hash for logging and caching, and the evaluator
    keeps the readable id for its reports.
    """
    id: str
    question: str
    sources: tuple[Snippet, ...]


@dataclass(frozen=True)
class Checkpoint:
    """An intermediate trajectory requirement for multi-step questions."""
    kind: CheckpointKind
    value: Any
    tolerance: float = 0.0

    @staticmethod
    def from_dict(d: dict) -> "Checkpoint":
        _reject_unknown(d, _CHECKPOINT_KEYS, "checkpoint")
        return Checkpoint(
            kind=CheckpointKind(_require(d, "kind")),
            value=_require(d, "value"),
            tolerance=float(d.get("tolerance", 0.0)),
        )


@dataclass
class GoldenCase:
    id: str
    question: str
    sources: list[Snippet]
    gold_answer: Optional[str]
    gold_source_ids: list[str]
    expected_behavior: ExpectedBehavior
    difficulty: Difficulty = Difficulty.SINGLE_HOP
    split: str = "frozen"
    adversarial: Optional[Adversarial] = None
    checkpoints: list[Checkpoint] = field(default_factory=list)
    notes: str = ""

    def view(self) -> CaseView:
        """The label-free projection handed to the system under test."""
        opaque = "case-" + hashlib.sha256(self.id.encode()).hexdigest()[:12]
        return CaseView(id=opaque, question=self.question,
                        sources=tuple(self.sources))

    @property
    def must_abstain(self) -> bool:
        return self.expected_behavior is ExpectedBehavior.UNANSWERABLE_MUST_ABSTAIN

    @property
    def is_answerable(self) -> bool:
        return self.expected_behavior in (
            ExpectedBehavior.ANSWERABLE,
            ExpectedBehavior.PARTIALLY_ANSWERABLE,
            ExpectedBehavior.CONFLICTING_SOURCES,
        )

    def snippet_ids(self) -> set[str]:
        return {s.id for s in self.sources}

    @staticmethod
    def from_dict(d: dict) -> "GoldenCase":
        _reject_unknown(d, _CASE_KEYS, f"case {d.get('id')!r}")
        behavior = ExpectedBehavior(_require(d, "expected_behavior"))
        gold_answer = d.get("gold_answer")
        if behavior is ExpectedBehavior.UNANSWERABLE_MUST_ABSTAIN:
            if gold_answer not in (None, ""):
                raise ValueError(
                    f"case {d.get('id')!r}: must-abstain case cannot carry a gold_answer"
                )
        sources = [Snippet.from_dict(s) for s in _require(d, "sources")]
        source_ids = {s.id for s in sources}
        if len(source_ids) != len(sources):
            raise ValueError(f"case {d.get('id')!r}: duplicate snippet ids in sources")

        gold_ids = [str(x) for x in d.get("gold_source_ids", [])]
        unknown = [g for g in gold_ids if g not in source_ids]
        if unknown:
            raise ValueError(
                f"case {d.get('id')!r}: gold_source_ids reference unknown snippets {unknown}"
            )

        # Answerable cases MUST carry a gold answer and gold supporting sources,
        # otherwise answer-correctness and retrieval cannot be graded and the
        # case would silently earn free credit.
        if behavior is not ExpectedBehavior.UNANSWERABLE_MUST_ABSTAIN:
            if gold_answer in (None, ""):
                raise ValueError(
                    f"case {d.get('id')!r}: answerable case must carry a gold_answer"
                )
            if not gold_ids:
                raise ValueError(
                    f"case {d.get('id')!r}: answerable case must carry gold_source_ids"
                )

        adv = d.get("adversarial")
        return GoldenCase(
            id=str(_require(d, "id")),
            question=str(_require(d, "question")),
            sources=sources,
            gold_answer=gold_answer,
            gold_source_ids=gold_ids,
            expected_behavior=behavior,
            difficulty=Difficulty(d.get("difficulty", "single_hop")),
            # a typo'd split would silently vanish from the drift check, so the
            # vocabulary is closed like every other enum here
            split=Split(d.get("split", "frozen")).value,
            adversarial=Adversarial(adv) if adv else None,
            checkpoints=[Checkpoint.from_dict(c) for c in d.get("checkpoints", [])],
            notes=str(d.get("notes", "")),
        )


# --------------------------------------------------------------------------- #
# What the system under test must return (the adapter contract)                 #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Citation:
    """A pointer from a claim in the answer to a retrieved snippet.

    `claim` is the sentence/clause the citation is attached to. `snippet_id`
    must resolve to a snippet that was actually retrieved.
    """
    snippet_id: str
    claim: str

    @staticmethod
    def from_dict(d: dict) -> "Citation":
        return Citation(
            snippet_id=str(_require(d, "snippet_id")),
            claim=str(d.get("claim", "")),
        )


@dataclass
class SUTOutput:
    """The structured result the adapter returns for one case.

    Critical fields for fail-closed accounting:
      - abstained: the agent refused to answer.
      - model_was_called: did generation actually invoke the model? We assert
        this is False when context is empty (no spend before grounding).
      - prompt_to_model: the exact string handed to the generation model, so
        the grounding-isolation check can prove no answer leakage.
      - retrieved_ids: ordered list of snippet ids the retriever/reranker
        surfaced (order matters for rerank checks).
    """
    answer: Optional[str]
    citations: list[Citation]
    retrieved_ids: list[str]
    abstained: bool
    model_was_called: bool
    prompt_to_model: Optional[str] = None
    # optional: a deterministically-produced aggregate the agent computed
    computed_aggregate: Optional[float] = None
    raw: dict = field(default_factory=dict)

    @staticmethod
    def from_dict(d: dict) -> "SUTOutput":
        return SUTOutput(
            answer=d.get("answer"),
            citations=[Citation.from_dict(c) for c in d.get("citations", [])],
            retrieved_ids=[str(x) for x in d.get("retrieved_ids", [])],
            abstained=bool(d.get("abstained", False)),
            model_was_called=bool(d.get("model_was_called", False)),
            prompt_to_model=d.get("prompt_to_model"),
            computed_aggregate=d.get("computed_aggregate"),
            raw=dict(d.get("raw", {})),
        )
