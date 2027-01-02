import hashlib
import json
import runpy
import subprocess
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


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.chdir(tmp_path)
    return runpy.run_path(str(EVIDENCE))


def observation(ledger, name, benchmark="figure6", investigation=None, seed=7, binary="adopted",
                result_kind="completed"):
    request = {"benchmark": benchmark}
    if investigation is not None:
        request["investigation"] = investigation
    # Model sensitivity results use identical seed IDs, but the candidate
    # differs from the adopted reference and must keep its own run identity.
    run = f"{name}/result.json"
    receipt = f"batches/{name}/result.json"
    artifacts = {
        f"research/{run}": {
            "experiment_id": f"{name}-run", "revision": "model-revision", "binary_sha256": binary,
            "configured_conditions": {"seed": seed},
            "experiment_inputs": {"files": {"model.yaml": f"{name}-inputs"}},
        },
        f"research/{receipt}": {"attempts": [{"record": run, "status": "passed"}]},
        f"research/batches/{name}/request.json": request,
    }
    data = {path: json.dumps(body).encode() for path, body in artifacts.items()}
    return ledger["archive_batch"]({
        "id": name, "benchmark": benchmark, "status": "observed", "result_kind": result_kind,
        "batch_receipt": receipt, "artifacts": {path: ledger["sha"](body) for path, body in data.items()},
    }, data)


def test_figure6_tradeoff_improves_the_assignment_without_awarding_credit(ledger):
    baseline = observation(ledger, "one-minute")
    observation(ledger, "table3", benchmark="table3")
    plan = {
        "question": "Does censoring explain the full Figure 6 mismatch?",
        "baseline": baseline,
        "predictions": {"censoring": "A longer window improves the long tail and the guards pass.",
                        "tradeoff": "The long tail improves but a guard regresses."},
        "decision": "Retain or change the observation window.",
        "protect": ["table3-run-duration-means"],
    }
    ledger["check_investigation"]({"benchmark": "figure6", "investigation": plan})
    candidate = observation(ledger, "three-minute", investigation=plan, binary="candidate")
    before = ledger["comparison_history"]("figure6", baseline=baseline, limit=1)
    assert [row["evidence_entry"] for row in before["observations"]] == [candidate, baseline]
    assert before["observations"][0]["needs_finding"]

    data = b"Long-tail residual improved; c@4 no longer passes on paired seeds."
    Path("window-result.md").write_bytes(data)
    finding = {
        "observation": candidate, "outcome": "supports", "hypothesis": "tradeoff",
        "finding": "Longer observation exposes censoring but worsens c@4.",
        "next_decision": {
            "action": "reanalyze",
            "reason": "Retain the adopted window and quantify censoring before another run.",
            "reopen_when": "A corrected estimator improves the tail while protecting c@4 on paired seeds.",
        },
        "evidence": {"path": "workspace/window-result.md", "sha256": ledger["sha"](data)},
    }
    with pytest.raises(ValueError, match="supported hypothesis"):
        ledger["archive_finding"]({**finding, "hypothesis": "unplanned"})
    recorded = ledger["archive_finding"](finding)
    ledger["check_investigation"]({
        "benchmark": "figure6", "investigation": {**plan, "prior_finding": recorded["evidence_entry"]},
    })
    with pytest.raises(ValueError, match="archived investigation finding"):
        ledger["check_investigation"]({"benchmark": "figure6", "investigation": {**plan, "prior_finding": candidate}})

    after = ledger["comparison_history"]("figure6", baseline=baseline, limit=1)
    result, reference = after["observations"]
    assert result["finding_entry"] == recorded["evidence_entry"]
    assert result["hypothesis"] == "tradeoff"
    assert not result["needs_finding"]
    assert result["next_decision"]["action"] == "reanalyze"
    assert result["reproduction"] == "provisional"
    assert result["declares_requested_baseline"]
    assert result["runs"][0]["binary_sha256"] == "candidate"
    assert reference["is_requested_baseline"]
    assert reference["runs"][0]["input_hashes"] == {"model.yaml": "one-minute-inputs"}
    assert reference["investigation"] is None


def test_investigation_requires_a_baseline_for_its_own_comparison(ledger):
    plan = {
        "question": "Which explanation fits the result?",
        "baseline": observation(ledger, "table3-baseline", benchmark="table3"),
        "predictions": {"first": "The observed residual decreases.", "second": "The residual stays level."},
        "decision": "Choose the next method.",
        "protect": [],
    }
    with pytest.raises(ValueError, match="completed observation for the same benchmark"):
        ledger["check_investigation"]({"benchmark": "figure6", "investigation": plan})


def test_failed_analysis_informs_repair_without_supporting_a_hypothesis(ledger):
    entry = observation(ledger, "window-analysis", result_kind="analysis-failed")
    data = b"The analyzer omitted censored observations."
    Path("analysis-error.md").write_bytes(data)
    finding = {
        "observation": entry, "outcome": "supports", "hypothesis": "censoring",
        "finding": "The analyzer cannot measure the proposed censoring distinction.",
        "next_decision": {"action": "reanalyze", "reason": "Repair the analyzer for the retained run.",
                          "reopen_when": "A fixture shows that censored observations are represented."},
        "evidence": {"path": "workspace/analysis-error.md", "sha256": ledger["sha"](data)},
    }
    with pytest.raises(ValueError, match="incomplete batch"):
        ledger["archive_finding"](finding)
    ledger["archive_finding"]({**finding, "outcome": "incompatible", "hypothesis": None})
    result = ledger["comparison_history"]("figure6")["observations"][0]
    assert result["outcome"] == "incompatible"
    assert result["next_decision"]["action"] == "reanalyze"
    assert result["reproduction"] == "provisional"


def test_history_preserves_a_reviewed_computation_without_a_simulation_receipt(ledger):
    receipt = json.dumps({"kind": "computation", "exit_code": 0}).encode()
    entry = ledger["archive_batch"]({
        "id": "capillary-equation", "benchmark": "capillary", "status": "observed",
        "result_kind": "completed", "receipt_kind": "computation", "computation_receipt": "computation.json",
        "artifacts": {"computation.json": ledger["sha"](receipt)},
    }, {"computation.json": receipt})
    ledger["archive_batch"]({
        "id": "capillary-equation", "benchmark": "capillary", "status": "reviewed",
        "observation": entry, "reproduction": "reproduced", "artifacts": {},
    }, {})
    result = ledger["comparison_history"]("capillary", baseline=entry)["observations"][0]
    assert result["computation_receipt"] == "computation.json"
    assert result["computation"]["exit_code"] == 0
    assert result["batch_receipt"] is None
    assert result["runs"] == []
    assert result["reproduction"] == "reproduced"


def scoped_review(ledger, scope, invocation, *, config="c", contract="final", analyzer="a"):
    def digest(char):
        return char * 64

    run_path = f"research/{invocation}/result.json"
    folder = f"research/batches/{scope}-{invocation}"
    analyzed = f"{folder}/analysis-01.json"
    spec = {"path": f"research/{scope}.json", "sha256": digest("e")}
    run = {"status": "passed", "simulation_exit": 0, "experiment_id": invocation, "final_contract": contract,
           "engine_source": digest("e"), "binary_sha256": digest("b"),
           "experiment_inputs": {"arguments": ["/sandbox/workspace/model.yaml"],
                                 "files": {"/sandbox/workspace/model.yaml": digest(config)}}}
    artifacts = {
        run_path: run,
        f"{folder}/request.json": {"measurement_spec": spec},
        f"{folder}/result.json": {"attempts": [{"record": run_path.removeprefix("research/"),
                                                "analysis": {"path": analyzed.removeprefix("research/"),
                                                             "script_sha256": digest(analyzer)}}]},
        analyzed: {"passed": True},
    }
    data = {path: json.dumps(body).encode() for path, body in artifacts.items()}
    observed = ledger["archive_batch"]({"id": scope, "status": "observed", "result_kind": "completed",
        "batch_receipt": f"{folder}/result.json".removeprefix("research/"),
        "artifacts": {path: ledger["sha"](body) for path, body in data.items()}}, data)
    review = ledger["archive_batch"]({"id": scope, "status": "reviewed", "observation": observed,
        "scope": scope, "reproduction": "reproduced", "method_tested": {"sha256": digest("f")},
        "artifacts": {}}, {})
    return review, {"measurement_spec": spec, "analyzer": {"sha256": digest("a")},
                    "method_tested": {"sha256": digest("f")}}


def test_candidate_adoption_rejects_mixed_configurations(ledger):
    first, _ = scoped_review(ledger, "figure", "trial-1")
    incompatible, _ = scoped_review(ledger, "table", "trial-2", config="d")
    with pytest.raises(ValueError, match="different engine builds or configurations"):
        ledger["candidate_evidence"]({"figure": first, "table": incompatible})


def test_acceptance_requires_same_frozen_invocation_and_measurement(ledger):
    first, figure = scoped_review(ledger, "figure", "run-1")
    second, table = scoped_review(ledger, "table", "run-1")
    entries = {"figure": first, "table": second}
    contract = {"id": "final", "model": ledger["candidate_evidence"](entries)["model"],
                "claims": {"figure": figure, "table": table}}
    verified = ledger["candidate_evidence"](entries, contract=contract)
    assert len(verified["invocations"]) == 1

    separate, _ = scoped_review(ledger, "table", "run-2")
    with pytest.raises(ValueError, match="requires one invocation"):
        ledger["candidate_evidence"]({"figure": first, "table": separate}, contract=contract)

    changed, _ = scoped_review(ledger, "table", "run-1", analyzer="d")
    with pytest.raises(ValueError, match="changed its frozen criterion or method"):
        ledger["candidate_evidence"]({"figure": first, "table": changed}, contract=contract)


def test_archived_run_without_local_snapshots_can_be_reused_as_evidence(ledger, monkeypatch):
    reviewed, _ = scoped_review(ledger, "figure", "legacy-run")
    observed = ledger["read_entry"](ledger["REF"], reviewed)["observation"]
    monkeypatch.syspath_prepend(str(EVIDENCE.parent))
    steps = runpy.run_path(str(EVIDENCE.with_name("experiment_steps.py")))
    index = steps["index_archive"]()["entries"]
    assert list(index.values()) == [observed]
    key = next(iter(index))
    result = steps["check_reuse"]({"evidence_entry": observed, "experiment": key})
    assert result["status"] == "already-run"
    assert result["fact"]["evidence_entry"] == observed
    assert not result["records"]
