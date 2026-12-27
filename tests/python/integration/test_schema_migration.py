"""Compare v1 preparation and stable-ID trajectories across an authoring cutover."""

import csv
import json
import os
import subprocess

import numpy as np
import pytest
from schema_golden import EXAMPLES, FIXTURES, RESIDENT, SHORT, inputs, prepared, simulate, snapshot

PRECISION = os.getenv("PHYSICELL_GOLDEN_PRECISION", "fp32")
REFERENCE = json.loads((FIXTURES / f"prepared-{PRECISION}.json").read_text())
LIVE = FIXTURES / f"serial-{PRECISION}.npz"
CLI = os.getenv("PHYSICELL_GOLDEN_CLI")
requires_capture = pytest.mark.skipif(not os.getenv("PHYSICELL_CAPTURE"), reason="Run make check-schema-golden")
requires_cli = pytest.mark.skipif(not CLI, reason="Set PHYSICELL_GOLDEN_CLI to a matching reference CLI")


def test_field_coverage(tmp_path):
    from api.test_schema_contract import CONTRACT, reachable, witnessed

    tables, *_, retired = CONTRACT
    active = reachable(tables, "Model")
    supplied = {}
    for case in SHORT + RESIDENT:
        directory = tmp_path / case
        directory.mkdir()
        model, _ = inputs(case, directory)
        supplied[case] = set(witnessed(model.to_object()))
    with (FIXTURES / "coverage.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {f"{t}.{k}": kind for t, fields in tables.items() for k, kind in fields.items()}
    assert len(rows) == len(expected)
    assert {r["old_schema_field"]: r["wire_type"] for r in rows} == expected
    for row in rows:
        field = tuple(row["old_schema_field"].split("."))
        assert row["new_schema_field_or_conversion"] and row["migration_policy"]
        for column in ("prepared_input_witness", "behavioral_witness"):
            case = row[column]
            if field in retired:
                assert case == "FlatBuffers.UpgradeRetiredMetadataSlots"
            elif field[0] not in active:
                assert case == "test_python_parity[Study]"
            else:
                assert field in supplied[case], row


def test_reference_inventory():
    assert REFERENCE.keys() == set(EXAMPLES + SHORT + RESIDENT)
    tumor = REFERENCE["tumor_immune_extended"]
    assert (len(tumor["definition"]), tumor["substrates"], tumor["signals"]) == (7, 4, 23)
    assert tumor["locations"] == 2800 and tumor["batches"] == [[144000, 100], [288000, 100]]
    brain = REFERENCE["glioblastoma"]
    assert (len(brain["definition"]), brain["substrates"]) == (4, 2)
    assert brain["locations"] == 80000 and brain["batches"] == [[0, 300]]
    assert REFERENCE["clear"]["definition"] != REFERENCE["parent"]["definition"]
    with np.load(LIVE, allow_pickle=False) as archive:
        assert {k.split("/")[0] for k in archive.files} == set(SHORT + RESIDENT)
        for case in SHORT + RESIDENT:
            assert archive[f"{case}/final_cells"].dtype.itemsize == int(PRECISION[2:]) // 8
        # Independent planar volume balance. mM times cubic microns / 1000 gives fmol.
        scale = 200 * 200 * 50 / 1000
        assert archive["limited/initial_fields"][0].item() * scale == pytest.approx(2)
        assert archive["limited/final_fields"][0].item() == pytest.approx(0)
        assert archive["limited/final_fields"][2].item() * scale == pytest.approx(3)
        assert archive["disabled/final_fields"][0].item() * scale == pytest.approx(2)
        assert archive["disabled/final_fields"][2].item() == 0
        assert archive["lifecycle/final_ids"].tolist() == [0, 2, 4, 5]
        assert archive["scheduled/final_ids"].tolist() == [0, 1, 2]


@requires_capture
@pytest.mark.parametrize("case", EXAMPLES + SHORT + RESIDENT)
def test_prepared_inputs(case, tmp_path):
    assert prepared(case, tmp_path) == REFERENCE[case]


@requires_cli
@pytest.mark.parametrize("case", SHORT + RESIDENT)
def test_short_run(case, tmp_path):
    actual = simulate(case, tmp_path)
    with np.load(LIVE, allow_pickle=False) as archive:
        assert actual.keys() == {k.split("/")[1] for k in archive.files if k.startswith(case + "/")}
        for key, value in actual.items():
            expected = archive[f"{case}/{key}"]
            if expected.dtype.kind == "f" and key.endswith(("_fields", "_cells", "_totals")):
                rtol, atol = (1e-5, 2e-7) if PRECISION == "fp32" else (1e-12, 1e-14)
                np.testing.assert_allclose(value, expected, rtol=rtol, atol=atol, err_msg=key)
            else:
                np.testing.assert_array_equal(value, expected, err_msg=key)


@requires_cli
def test_checkpoint_identity(tmp_path):
    model, source = inputs("lifecycle", tmp_path)
    checkpoint = tmp_path / "checkpoint"
    command = [CLI, source, "--snapshots", "on", "--snapshot-format", "compact", "--capacity", "8"]
    subprocess.run([*command, "--run-dir", tmp_path / "full", "--checkpoint", checkpoint,
                    "--checkpoint-interval", "1"], check=True)
    subprocess.run([*command, "--run-dir", tmp_path / "resume", "--resume", checkpoint], check=True)
    full = snapshot(tmp_path / "full/final.json")
    resumed = snapshot(tmp_path / "resume/final.json")
    for key in full:
        np.testing.assert_array_equal(full[key], resumed[key])
    model.settings["options"]["random_seed"] = 31
    source.write_text(model.to_yaml())
    result = subprocess.run([*command, "--run-dir", tmp_path / "changed", "--resume", checkpoint],
                            capture_output=True, text=True)
    assert result.returncode == 1 and "checkpoint" in result.stderr.lower()


@requires_capture
@pytest.mark.parametrize(("case", "path", "invalid", "diagnostic"), [
    ("parent", "cell_definitions.1.ID", 0, "duplicate"),
    ("cycle", "cell_definitions.0.phenotype.cycle.initial_phase", 400, "phase"),
    ("simple", "cell_definitions.0.phenotype.motility.options.chemotaxis.substrate", "missing_field", "missing_field"),
    ("limited", "cell_definitions.0.phenotype.metabolism.uptake.0.max_rate", -1, "max_rate"),
    ("replication", "cell_definitions.0.phenotype.intracellular_chemistry.replication.nucleotide", "absent", "absent"),
    ("plate", "cell_definitions.0.phenotype.spreading.relaxation_min", -1, "relaxation"),
    ("sheet", "finite_voronoi.radius_um", -1, "radius"),
    ("scheduled", "cell_insertions.0.cells.0.cell_type", "absent", "absent"),
    ("selected", "save.full_data.flux_columns.0", "unknown_column", "unknown_column"),
])
def test_rejected_inputs(case, path, invalid, diagnostic, tmp_path):
    model, yaml_path = inputs(case, tmp_path)
    target = model.settings
    *parents, key = [int(part) if part.isdigit() else part for part in path.split(".")]
    for parent in parents:
        target = target[parent]
    target[key] = invalid
    yaml_path.write_text(model.to_yaml())
    binary = tmp_path / "invalid.bin"
    binary.write_bytes(model.to_bytes())
    for mode, source in [("yaml", yaml_path), ("binary", binary)]:
        result = subprocess.run([os.environ["PHYSICELL_CAPTURE"], mode, source, tmp_path / "records"],
                                text=True, capture_output=True)
        assert result.returncode == 1 and diagnostic in result.stderr.lower(), result.stderr
