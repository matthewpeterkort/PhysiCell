"""Compare v1 preparation and stable-ID trajectories across an authoring cutover."""

import json
import os
import subprocess

import numpy as np
import pytest
from physicell import Model, Snapshot
from schema_golden import EXAMPLES, FIXTURES, RESIDENT, ROOT, SHORT, inputs, prepared, simulate, snapshot

PRECISION = os.getenv("PHYSICELL_GOLDEN_PRECISION", "fp32")
REFERENCE = json.loads((FIXTURES / f"prepared-{PRECISION}.json").read_text())
LIVE = FIXTURES / f"serial-{PRECISION}.npz"
CLI = os.getenv("PHYSICELL_GOLDEN_CLI")
requires_capture = pytest.mark.skipif(not os.getenv("PHYSICELL_CAPTURE"), reason="Run make check-schema-golden")
requires_cli = pytest.mark.skipif(not CLI, reason="Set PHYSICELL_GOLDEN_CLI to a matching reference CLI")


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


@requires_capture
def test_profiles_and_typed_rules_prepare_like_explicit_inputs(tmp_path):
    source = ROOT / "tests/fixtures/schema/profiles-and-rules.yaml"
    model = Model.from_yaml(source)
    binary = tmp_path / "model.bin"
    binary.write_bytes(model.to_bytes())
    records = tmp_path / "records"

    def capture(mode, path):
        subprocess.run([os.environ["PHYSICELL_CAPTURE"], mode, path, records],
                       check=True, stdout=subprocess.DEVNULL)
        return records.read_bytes()

    expected = capture("yaml", source)
    assert capture("binary", binary) == expected

    cells = model.settings["cells"]
    profile = model.settings["cell_profiles"]["motile"]
    for name in ("founder", "offspring"):
        cell = cells[name]
        del cell["profile"]
        for key in ("volume", "motility"):
            cell.setdefault(key, profile[key])
    del model.settings["cell_profiles"]
    model.settings["rules"] = [{"csv_data": (
        "founder,nutrient,increases,exit from cycle phase 0,0.01,0.25,2,0\n"
        "founder,custom:reporter,increases,nutrient secretion,0.03,0.25,2,0\n"
        "founder,contact with offspring,increases,adhesive affinity to offspring,2,1,2,0\n"
        "offspring,pressure,increases,custom:reporter,1,0.25,2,0\n"
    )}]
    explicit = tmp_path / "explicit.yaml"
    explicit.write_text(model.to_yaml())
    assert capture("yaml", explicit) == expected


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
def test_cell_specific_names_apply_to_inherited_pools_and_named_cells(tmp_path):
    source = ROOT / "tests/fixtures/schema/native-names.yaml"
    subprocess.run([CLI, source, "--run-dir", tmp_path, "--capacity", "8",
                    "--snapshots", "on", "--snapshot-format", "compact"], check=True)
    frame = Snapshot(tmp_path / "initial.json")
    assert frame.cell_column("chemical_pool_Tracer pool").tolist() == [2, 0]
    assert frame.cell_column("chemical_pool_Offspring tracer").tolist() == [0, 3]


@requires_capture
def test_external_names_are_not_alternate_species_identifiers(tmp_path):
    model = Model.from_yaml(ROOT / "tests/fixtures/schema/native-names.yaml")
    model.settings["native_names"]["species"]["tracer"] = "external_tracer"
    model.settings["initial"]["cells"][0]["pools_fmol"] = {"external_tracer": 2}
    yaml_path = tmp_path / "model.yaml"
    yaml_path.write_text(model.to_yaml())
    bytes_path = tmp_path / "model.bin"
    bytes_path.write_bytes(model.to_bytes())
    for mode, path in (("yaml", yaml_path), ("binary", bytes_path)):
        result = subprocess.run(
            [os.environ["PHYSICELL_CAPTURE"], mode, path, tmp_path / "records"], capture_output=True, text=True,
        )
        assert result.returncode == 1 and "Expected a canonical species reference" in result.stderr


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
    model.settings["options"]["seed"] = 31
    source.write_text(model.to_yaml())
    result = subprocess.run([*command, "--run-dir", tmp_path / "changed", "--resume", checkpoint],
                            capture_output=True, text=True)
    assert result.returncode == 1 and "checkpoint" in result.stderr.lower()


@requires_capture
@pytest.mark.parametrize(("case", "path", "invalid", "diagnostic"), [
    ("parent", "cells.child.id", 0, "duplicate"),
    ("cycle", "cells.hct116.cycle.initial_phase", 400, "phase"),
    ("simple", "cells.hct116.motility.chemotaxis.substrate", "missing_field", "missing_field"),
    ("limited", "cells.hct116.metabolism.uptake.glucose.max_rate", -1, "max_rate"),
    ("replication", "cells.hct116.intracellular_chemistry.replication.nucleotide", "absent", "absent"),
    ("plate", "cells.hct116.spreading.relaxation_min", -1, "relaxation"),
    ("sheet", "finite_voronoi.radius_um", -1, "radius"),
    ("scheduled", "insertions.0.cells.0.cell_type", "absent", "absent"),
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
