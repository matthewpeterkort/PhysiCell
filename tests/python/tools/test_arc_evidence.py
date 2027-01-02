import hashlib
import json
import runpy
from pathlib import Path

import pytest


EVIDENCE = Path(__file__).resolve().parents[3] / "tools/arc/openclaw/study-tools/decision_evidence.py"


def test_capillary_equation_cannot_enter_simulation_archive(tmp_path, monkeypatch):
    evidence = runpy.run_path(str(EVIDENCE))
    validate = evidence["measurement_spec"]
    monkeypatch.setitem(validate.__globals__, "RESEARCH", tmp_path)
    # Table 2 case from the two rejected capillary review attempts.
    spec = {
        "scope": "Capillary concentration profile under the paper conditions",
        "locator": "Table 2 and Futrelle & Berg equation (4)",
        "required_seeds": [7, 42, 123],
        "cases": [{
            "name": "serine-mean-concentration",
            "locator": "Table 2, serine gradient",
            "expected": {"value": 9.5, "unit": "µM", "uncertainty": 2.7, "distance_um": 577},
        }],
    }

    def reference(fields):
        data = json.dumps(fields).encode()
        (tmp_path / "capillary.json").write_bytes(data)
        return {"path": "research/capillary.json", "sha256": hashlib.sha256(data).hexdigest()}

    assert validate(reference(spec))[0] == "research/capillary.json"
    with pytest.raises(ValueError, match="verification-unsupported.*no simulation batch"):
        validate(reference(dict(spec, evidence_kind="computation")))
