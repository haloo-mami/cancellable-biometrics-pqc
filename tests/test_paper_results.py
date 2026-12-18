"""Paper evidence checks use synthetic inputs, never ignored experiment runs."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest

from tools.verify_paper_results import EvidenceError, same, write_tables, vector, verify_dataset


@pytest.mark.parametrize("tampering", ["changed", "missing", "extra", "short_list", "boolean_number"])
def test_same_rejects_tampered_nested_metrics(tampering):
    expected = {"performance": {"eer": 0.031, "interval": [0.01, 0.06], "passed": True}}
    actual = deepcopy(expected)
    nested = actual["performance"]
    if tampering == "changed":
        nested["interval"][1] = 0.6
    elif tampering == "missing":
        del nested["eer"]
    elif tampering == "extra":
        nested["unrecorded_accuracy"] = 1.0
    elif tampering == "short_list":
        nested["interval"].pop()
    else:
        nested["passed"] = 1
    with pytest.raises(EvidenceError, match="performance"):
        same(actual, expected)


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("side", ["actual", "expected", "both"])
def test_same_rejects_nonfinite_values_even_when_both_reports_agree(nonfinite, side):
    actual = {"uncertainty": {"interval": [0.0, 0.1]}}
    expected = deepcopy(actual)
    if side in ("actual", "both"):
        actual["uncertainty"]["interval"][1] = nonfinite
    if side in ("expected", "both"):
        expected["uncertainty"]["interval"][1] = nonfinite
    with pytest.raises(EvidenceError, match=r"uncertainty\.interval\[1\]: numeric mismatch"):
        same(actual, expected)


def test_tables_preserve_metric_units_attack_denominators_and_evidence_scope(tmp_path):
    row = {
        "dataset": "FVC2004DB2A_embeddings",
        "original": {"eer": 0.041},
        "protected": {"eer": 0.033, "far": 0.02, "tar": 0.95},
        "eer_change": -0.008,
        "tar_drop": 0.01,
        "intervals": {"eer_increase": [-0.02, 0.015], "tar_drop": [-0.01, 0.02]},
        "linkage": {"cross_application": {"auc": 0.517}, "cross_renewal": {"auc": 0.492}},
        "local_complete_decode_successes": 0,
        "local_targets": 7,
        "full_secret_successes": 5,
        "full_secret_targets": 7,
        "operational_pass": False,
        "data_labels_verified": False,
    }
    output = tmp_path / "paper"
    write_tables([row], output)
    markdown = (output / "verified_results.md").read_text(encoding="utf-8")
    latex = (output / "verified_results.tex").read_text(encoding="utf-8")
    assert "| FVC2004 DB2A | 4.10% | 3.30% | 2.00% | 95.00% | -0.800 | [-2.000, 1.500] |" in markdown
    assert "| FVC2004 DB2A | 0/7 | 5/7 | 0.517 | 0.492 | False |" in markdown
    assert "Complete decode / targets" in markdown
    assert "Full-secret substitute / targets" in markdown
    assert "Zero complete decodes does not imply zero individual blocks recovered" in markdown
    assert "not a cryptographic proof" in markdown
    assert "does not establish perfect unlinkability" in markdown
    assert "FVC2004 DB2A & 4.10\\% & 3.30\\% & 2.00\\% & 95.00\\%" in latex
    assert "FVC2004 DB2A & 0/7 & 5/7 & 0.517 & 0.492" in latex
    assert "FVC2004 DB2A & -0.800 & [-2.000, 1.500] & 1.000 & [-1.000, 2.000]" in latex
    assert "Partial block-recovery counts were not logged" in latex
    assert "Near-chance linkage AUC does not prove unlinkability" in latex
    assert "EER is not overall accuracy" in latex


def test_cli_fails_without_creating_output_when_no_reports_exist(tmp_path):
    script = Path(__file__).resolve().parents[1] / "tools" / "verify_paper_results.py"
    output = tmp_path / "uncreated" / "paper"
    result = subprocess.run(
        [sys.executable, str(script), "--results-root", str(tmp_path / "missing-results"),
         "--output-dir", str(output)],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert "Evidence verification failed: No research reports found" in result.stderr
    assert not result.stdout
    assert not output.parent.exists()


@pytest.mark.parametrize("values,options", [
    ([0.2, float("nan")], {}),
    ([[0.2, 0.3]], {}),
    ([], {}),
    ([0.2], {"length": 2}),
    ([0, 2], {"binary": True}),
    ([1, 1], {"binary": True}),
    ([0.2, 1.1], {"bounds": (0, 1)}),
])
def test_untrusted_score_vectors_cannot_hide_invalid_or_misaligned_inputs(values, options):
    with pytest.raises(EvidenceError):
        vector(values, "untrusted scores", **options)


def test_verifier_cannot_accept_an_empty_source_hash_record(tmp_path, monkeypatch):
    import tools.verify_paper_results as verifier
    folder = tmp_path/"synthetic"
    report = {"dataset": "synthetic", "performance": {}, "unlinkability": {},
              "non_invertibility": {}, "revocability": {}, "provenance": {"source_sha256": {}}}
    monkeypatch.setattr(verifier, "load", lambda path: report if path.name == "research.json" else {})
    with pytest.raises(EvidenceError, match="source module set"):
        verify_dataset(folder)
