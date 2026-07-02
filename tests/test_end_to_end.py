"""End-to-end smoke test that mirrors the demo flow in the README."""
from pathlib import Path

from qaeval.cli import main

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = str(ROOT / "data" / "golden")
BUGGY = str(ROOT / "data" / "golden_buggy")


def test_cli_run_clean(capsys):
    code = main(["run", "--data", GOLDEN])
    assert code == 0
    out = capsys.readouterr().out
    assert "faithfulness_rate" in out
    assert "abstention_recall" in out


def test_cli_gate_blocks_on_buggy(tmp_path, capsys):
    # build a clean baseline first
    base = tmp_path / "baseline.json"
    assert main(["baseline", "--data", GOLDEN, "--out", str(base)]) == 0
    # gating the buggy set with the buggy adapter must block (exit code 1)
    code = main(["gate", "--data", BUGGY, "--baseline", str(base),
                 "--adapter", "qaeval.buggy_hub:make_adapter"])
    assert code == 1
    assert "BLOCK" in capsys.readouterr().out


def test_cli_calibrate(capsys):
    labels = str(ROOT / "data" / "calibration" / "human_labels.jsonl")
    code = main(["calibrate", "--data", GOLDEN, "--labels", labels, "--min-exact", "0.7"])
    assert code in (0, 2)  # passes or flags retune, both are valid exits
    assert "calibration" in capsys.readouterr().out
