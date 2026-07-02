"""
Drift monitor + time-series log.

The frozen golden split is re-run on a schedule (nightly). Every headline
metric is appended to a JSONL time series. Three drift signals are watched:

  - score drift     : faithfulness / correctness moving down vs the trailing
                      window (a model-provider or corpus change with no code
                      change).
  - abstention drift: abstention_recall or over_refusal_rate moving outside a
                      band (over-confidence or over-refusal creeping in).
  - retrieval drift : retrieval_recall_at_k shifting (index/embedding change).

When a metric crosses its band an alert is produced. The alert sink is
pluggable: the default just collects them; in your environment you would wire
`notify` to your paging path (Slack, PagerDuty, email).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Callable, Optional

from .metrics import Scoreboard

# default alarm bands: how far a metric may move from the trailing mean before
# it pages. Tuned conservative; override per deployment.
DEFAULT_BANDS = {
    "faithfulness_rate": 0.03,
    "answer_correctness": 0.03,
    "citation_precision": 0.03,
    "abstention_recall": 0.03,
    "over_refusal_rate": 0.05,
    "retrieval_recall_at_k": 0.03,
}

# metrics where movement in EITHER direction is a signal (not a "higher is
# strictly better" metric). Everything else only pages on a drop.
_TWO_SIDED = frozenset({"over_refusal_rate"})


@dataclass
class DriftAlert:
    metric: str
    current: float
    trailing_mean: float
    delta: float
    band: float

    @property
    def message(self) -> str:
        direction = "up" if self.delta > 0 else "down"
        return (f"DRIFT {self.metric}: {direction} {self.delta:+.3f} "
                f"(now {self.current:.3f} vs trailing {self.trailing_mean:.3f}, "
                f"band +/-{self.band:.3f})")


def append_timeseries(scoreboard: Scoreboard, path: str | Path,
                      ts: Optional[float] = None) -> None:
    row = {"ts": ts if ts is not None else time.time(), **scoreboard.headline}
    p = Path(path)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def load_timeseries(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def detect_drift(
    history: list[dict],
    current: dict,
    *,
    window: int = 7,
    bands: dict[str, float] | None = None,
) -> list[DriftAlert]:
    """Compare current headline metrics against the trailing `window` rows."""
    bands = {**DEFAULT_BANDS, **(bands or {})}
    trailing = history[-window:]
    alerts: list[DriftAlert] = []
    for metric, band in bands.items():
        cur = current.get(metric)
        if cur is None:
            continue
        past = [row[metric] for row in trailing
                if row.get(metric) is not None]
        if len(past) < 2:  # need a baseline to compare against
            continue
        tm = mean(past)
        delta = cur - tm
        if abs(delta) <= band:
            continue
        if metric in _TWO_SIDED:
            # over_refusal_rate drifts in EITHER direction matter.
            alerts.append(DriftAlert(metric, cur, tm, delta, band))
        elif delta < 0:
            # "good" metrics (faithfulness, recall, abstention recall, ...)
            # only page when they DROP; an improvement is not an incident.
            alerts.append(DriftAlert(metric, cur, tm, delta, band))
    return alerts


def run_drift_check(
    scoreboard: Scoreboard,
    timeseries_path: str | Path,
    *,
    window: int = 7,
    bands: dict[str, float] | None = None,
    notify: Optional[Callable[[str], None]] = None,
    record: bool = True,
) -> list[DriftAlert]:
    history = load_timeseries(timeseries_path)
    alerts = detect_drift(history, scoreboard.headline, window=window, bands=bands)
    if record:
        append_timeseries(scoreboard, timeseries_path)
    if notify:
        for a in alerts:
            notify(a.message)
    return alerts
