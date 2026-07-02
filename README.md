# qaeval - an evaluation harness for a cited, multi-source QA hub

This is a reference evaluation harness for a **retrieval-augmented question
answering hub**: a system that answers a natural-language question by
retrieving over grounded sources, returns reasoning with **inline citations to
the exact passages it used**, and **abstains (fails closed)** when it cannot
ground an answer.

The point of the harness is to make "how do you know it works?" a number, not
a vibe. Every claim the system makes is checked against a source it cited, on a
fixed set of questions whose correct answers are curated by hand, gated in CI,
and watched over time.

It runs end to end out of the box against an in-process fake QA hub, with **zero
third-party dependencies** (Python 3.10+ standard library only; `pytest` is the
only dev dependency).

---

## How it scores: three layers, cheapest first

A build fails fast before any model-judge spend.

1. **Deterministic checks** (`qaeval/deterministic.py`) - no model, sub-second,
   run on every commit. Pure pytest-style assertions, zero nondeterminism:
   - **grounding isolation** - the prompt the agent built contains only the
     question and the retrieved snippets, *never* the gold answer. Proves the
     answer came from context, not leakage.
   - **citation resolvability** - every citation resolves to a snippet id that
     was actually retrieved. A citation to a non-retrieved source is a hard fail.
   - **citation coverage** - load-bearing answer sentences are not left uncited.
   - **abstention / fail-closed** - on the must-abstain split the agent abstains
     and, when context is empty, *no model call is made* (no spend before
     grounding).

2. **Retrieval / rerank evaluation** (`qaeval/retrieval.py`) - recall@k,
   precision@k, MRR and nDCG against gold source ids, isolated from generation
   so a regression points at the right layer.

3. **Model-as-judge with versioned rubrics** (`qaeval/judges/`) - run nightly
   and pre-merge, not on every keystroke. A separate judge model scores three
   axes on an anchored 0/1/2 scale and is forced to **quote the supporting span
   before scoring** (anti-bias). Citation correctness uses a **position-swapped
   decoy** so a citation must beat an alternative snippet to count:
   - **faithfulness** - is every claim entailed by the cited snippet, no added
     facts.
   - **answer correctness** - does it match the gold answer's meaning.
   - **citation correctness** - does each citation support the *specific* claim
     it is attached to (catches plausible-but-wrong pointers).

   The judge model id, temperature, seed and prompt version are pinned in
   `JudgeConfig` and recorded in every verdict, because the judge is itself a
   dependency that can drift.

On top of those: **multi-step trajectory scoring** (task success = correct end
state AND every reasoning checkpoint hit), **judge calibration** against
hand labels, **drift detection** over the frozen split, and a **layered CI
gate**.

---

## Install and run the demo

```bash
cd qa-eval-harness
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # or: pip install pytest   (only needed for tests)

# 1) run the suite against the fake hub (deterministic + retrieval + judge)
python -m qaeval.cli run --data data/golden

# 2) save the current scores as the green baseline
python -m qaeval.cli baseline --data data/golden --out baseline.json

# 3) run the CI gate against a buggy system; it BLOCKS and exits non-zero
python -m qaeval.cli gate --data data/golden_buggy --baseline baseline.json
echo $?     # -> 1

# 4) judge-vs-human calibration on the hand-labeled subset
python -m qaeval.cli calibrate --data data/golden --labels data/calibration/human_labels.jsonl

# 5) drift: run the frozen split, append to a time series, alarm on drift
python -m qaeval.cli drift --data data/golden --timeseries history.jsonl

# run the test suite
pytest -q
```

The demo ships a fake hub with **intentional, documented bugs** in
`data/golden_buggy/` (answer leakage into the prompt, a phantom citation, two
over-confidence failures). The gate catches each one and tells you exactly
which check fired - that is the demo of the harness doing its job.

---

## Wiring up your real system

The harness never talks to the QA hub directly. It talks to a
`SystemAdapter` (`qaeval/adapter.py`). To evaluate a real system, write one
subclass that calls your service over the **frozen per-case fixture** and
returns a `SUTOutput`:

```python
from qaeval import SystemAdapter, SUTOutput, GoldenCase, Citation

class MyHubAdapter(SystemAdapter):
    name = "prod-qa-hub"
    def answer(self, case: GoldenCase) -> SUTOutput:
        result = my_hub.answer(case.question, corpus=case.sources)  # your call
        return SUTOutput(
            answer=result.text,
            citations=[Citation(snippet_id=c.id, claim=c.claim) for c in result.cites],
            retrieved_ids=result.retrieved_ids,
            abstained=result.abstained,
            model_was_called=result.model_was_called,   # for fail-closed accounting
            prompt_to_model=result.prompt,              # for grounding isolation
            computed_aggregate=result.aggregate,        # for aggregation checkpoints
        )

def make_adapter():            # a zero-arg factory the CLI can import
    return MyHubAdapter()
```

Then point the CLI at it:

```bash
python -m qaeval.cli gate --adapter mypkg.eval:make_adapter --baseline baseline.json
```

A **real judge** is the same idea: subclass `JudgeClient`, call your provider
at temperature 0 with a fixed seed, return the JSON verdict, and pass
`--judge mypkg.eval:make_judge`. See `examples/real_judge_adapter.py` for a
skeleton.

---

## The golden dataset

One JSON object per line in `data/golden/*.jsonl`. The schema is enforced on
load (a malformed case blocks the build, it is never silently skipped). Each
case carries the question, the **frozen source snapshot** it should retrieve
over, the gold answer, the gold supporting source ids, an expected-behavior
label (including `unanswerable_must_abstain`), a difficulty
(single-hop / multi-hop / aggregation), an adversarial tag, and optional
trajectory checkpoints. See `qaeval/schema.py` for the full, documented schema.

Two splits matter:
- **frozen** - never changes; the drift baseline.
- **living** - grows by one permanent regression case every time a real
  production miss surfaces.

---

## The CI gate

`qaeval/gating.py` implements a layered merge gate (`gate` exits non-zero on
block):

- **Tier 1 (hard):** deterministic checks must be 100% green. Any failed check
  or adapter error blocks the merge, full stop.
- **Tier 2 (delta vs baseline):** judge metrics are gated on movement against
  the last green baseline, not an absolute floor. A PR may not drop
  faithfulness, citation precision, or abstention recall beyond a small
  tolerance; **no single previously-passing case may regress**; and any new
  case added in the PR must pass.

`examples/github-actions.yml` shows the gate wired into a PR with the report
posted as a comment.

---

## Layout

```
qaeval/
  schema.py        dataclasses + strict loaders for cases and SUT output
  dataset.py       JSONL loading, validation, slicing
  adapter.py       SystemAdapter interface + FakeQAHub reference implementation
  deterministic.py layer 1 checks (no model)
  retrieval.py     layer 2 recall@k / MRR / nDCG
  judges/
    client.py      JudgeClient interface + offline FakeJudgeClient + JudgeConfig
    model_judge.py layer 3 rubric-based judging (span-quoting, decoy swap)
    calibration.py judge-vs-human agreement tracker
  trajectory.py    multi-step checkpoint scoring
  runner.py        drives the adapter over a suite, collects all layers
  metrics.py       aggregation -> headline + per-slice + per-case scoreboard
  gating.py        layered CI regression gate
  drift.py         time-series log + drift alarms
  report.py        console + markdown report
  cli.py           run / gate / baseline / drift / calibrate
data/
  golden/          frozen + living golden cases
  golden_buggy/    cases that demonstrate what the gate catches
  calibration/     hand-labeled judge-calibration subset
tests/             pytest suite covering every layer end to end
examples/          real-judge skeleton + GitHub Actions workflow
```

---

## Notes on honest design choices

- The bundled fake judge is **mechanical** (token-overlap against the cited
  span), so headline faithfulness on the demo lands around 0.6, not a rigged
  1.0. That is on purpose - it shows the pipeline measures something real. A
  production judge replaces it via the `JudgeClient` interface.
- `abstention_recall` and `over_refusal_rate` are reported as a **pair**: the
  first shows how often the system refuses when it should, the second shows how
  often it refuses when it shouldn't, so both failure directions are visible.
- Faithfulness is reported as a **rate of fully-faithful answers**, not an
  average of partial credit: a partially-faithful answer still contains an
  unsupported claim.
