import json

import pytest

from physicell.analysis.receipts import check_case
from physicell.study_profiles import fingerprint


def test_case_receipt_checks_all_observation_tables_and_inventory(tmp_path):
    folder = tmp_path / "case"
    folder.mkdir()
    names = ("material.csv", "lifetimes.csv", "observed_lifetimes_F1.csv", "crossings.csv", "exchanges.csv")
    for name in names:
        (folder / name).write_text("value\n1\n")
    receipt = {"study_sha256": "study", "performance": {"path": "case"}, "tables_version": 2,
               "tables": {name: fingerprint(folder / name) for name in names}}
    (folder / "case.json").write_text(json.dumps(receipt))
    case = {"path": "case"}
    assert check_case(tmp_path, case, "study", required=True) == receipt

    target = folder / "observed_lifetimes_F1.csv"
    target.write_text("value\n2\n")
    with pytest.raises(ValueError, match="Changed observed_lifetimes_F1.csv"):
        check_case(tmp_path, case, "study", required=True)
    target.write_text("value\n1\n")
    target.unlink()
    with pytest.raises(ValueError, match="table inventory"):
        check_case(tmp_path, case, "study", required=True)
    target.write_text("value\n1\n")
    (folder / "unexpected.csv").write_text("value\n3\n")
    with pytest.raises(ValueError, match="table inventory"):
        check_case(tmp_path, case, "study", required=True)


def test_au565_comparison_rejects_legacy_case_receipts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("scripts/au565")
    from compare import read_run

    folder = tmp_path / "case"
    folder.mkdir()
    manifest = tmp_path / "study.json"
    manifest.write_text(json.dumps({"binary_sha256": "binary", "backend": "cpu", "protocol": {},
                                    "observation": {}, "cases": [{"path": "case"}]}))
    receipt = {"study_sha256": fingerprint(manifest), "performance": {"path": "case"}, "tables": {}}
    (folder / "case.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="does not verify lineage inputs"):
        read_run([tmp_path])
