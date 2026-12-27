"""Compare v1 preparation and stable-ID trajectories across an authoring cutover."""

import csv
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


def test_field_coverage(tmp_path):
    from api.test_schema_contract import FIELDS, reachable, witnessed

    tables = {}
    retired = set()
    for line in (FIXTURES / "wire-v1.txt").read_text().splitlines():
        table, *slots = line.split()
        fields = tables[table] = {}
        for slot in slots:
            field, kind, *flags = slot.split(":")
            fields[field] = kind
            if "deprecated" in flags:
                retired.add((table, field))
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
    relocated = {
        ("Model", "initial_conditions"): ("Model", "initial"),
        ("Model", "user_parameters"): ("InitialPopulation", "random_per_type"),
        ("Model", "cell_rules"): ("Model", "rules"),
        ("Model", "cell_insertions"): ("Model", "insertions"),
        ("InitialConditions", "cell_positions"): ("Model", "initial"),
        ("Options", "random_seed"): ("Options", "seed"),
        ("Options", "disable_automated_spring_adhesions"): ("Options", "automated_spring_adhesions"),
        ("Save", "SVG"): ("Save", "svg"),
        ("FullData", "enable"): ("FullData", "enabled"),
        ("Ruleset", "folder"): ("Ruleset", "filename"),
        ("Model", "microenvironment_setup"): ("Model", "substrates"),
        ("Microenvironment", "substrates"): ("Model", "substrates"),
        ("Microenvironment", "options"): ("Model", "field_options"),
        ("Substrate", "physical_parameter_set"): ("Substrate", "diffusion_coefficient"),
        ("Physical", "diffusion_coefficient"): ("Substrate", "diffusion_coefficient"),
        ("Physical", "decay_rate"): ("Substrate", "decay_rate"),
        ("Substrate", "Dirichlet_boundary_condition"): ("Substrate", "boundary"),
        ("Substrate", "Dirichlet_options"): ("Substrate", "faces"),
        ("FixedBoundary", "ID"): ("BoundaryFace", "face"),
        ("FieldOptions", "track_internalized_substrates_in_each_agent"): ("FieldOptions", "track_internalized_substrates"),
        ("Model", "cell_definitions"): ("Model", "cells"),
        ("CellDefinition", "parent_type"): ("Cell", "parent"),
        ("CellDefinition", "ID"): ("Cell", "id"),
        ("CellDefinition", "name"): ("Cell", "name"),
        ("CellDefinition", "phenotype"): ("Cell", "traits"),
        ("CellDefinition", "custom_data"): ("CellTraits", "custom_data"),
        ("CellDefinition", "initial_parameter_distributions"): ("CellTraits", "distributions"),
        ("ParameterDistributions", "enabled"): ("CellTraits", "distributions"),
        ("ParameterDistributions", "distributions"): ("CellTraits", "distributions"),
        ("Phenotype", "cell_interactions"): ("CellTraits", "interactions"),
        ("Phenotype", "cell_transformations"): ("CellTraits", "transformations"),
        ("Phenotype", "cell_integrity"): ("CellTraits", "integrity"),
        ("CellTransformations", "transformation_rates"): ("CellTraits", "transformations"),
        ("CellInteractions", "attack_rates"): ("CellInteractions", "attack"),
        ("CellInteractions", "fusion_rates"): ("CellInteractions", "fusion"),
        ("CellInteractions", "live_phagocytosis_rates"): ("CellInteractions", "live_phagocytosis"),
        ("Secretion", "secretion_rate"): ("Secretion", "rate"),
        ("Secretion", "secretion_target"): ("Secretion", "target"),
        ("Secretion", "uptake_rate"): ("Secretion", "uptake"),
        ("Secretion", "net_export_rate"): ("Secretion", "export_rate"),
        ("Mechanics", "cell_BM_adhesion_strength"): ("Mechanics", "cell_bm_adhesion_strength"),
        ("Mechanics", "cell_BM_repulsion_strength"): ("Mechanics", "cell_bm_repulsion_strength"),
        ("Mechanics", "cell_adhesion_affinities"): ("Mechanics", "affinities"),
        ("Mechanics", "options"): ("Mechanics", "relative_equilibrium"),
        ("MechanicsOptions", "set_relative_equilibrium_distance"): ("Mechanics", "relative_equilibrium"),
        ("MechanicsOptions", "set_absolute_equilibrium_distance"): ("Mechanics", "absolute_equilibrium"),
        ("Motility", "options"): ("Motility", "enabled"),
        ("MotilityOptions", "enabled"): ("Motility", "enabled"),
        ("MotilityOptions", "use_2D"): ("Motility", "planar"),
        ("MotilityOptions", "chemotaxis"): ("Motility", "chemotaxis"),
        ("MotilityOptions", "advanced_chemotaxis"): ("Motility", "advanced_chemotaxis"),
        ("AdvancedChemotaxis", "chemotactic_sensitivities"): ("AdvancedChemotaxis", "sensitivities"),
        ("Death", "phase_transition_rates"): ("Death", "transitions"),
        ("Death", "transition_rates"): ("Death", "transitions"),
        ("Death", "phase_durations"): ("Death", "durations"),
        ("Death", "code"): ("Death", "model"),
        ("Death", "name"): ("Death", "model"),
        ("Death", "death_rate"): ("Death", "rate"),
        ("Cycle", "code"): ("Cycle", "model"),
        ("Cycle", "name"): ("Cycle", "model"),
        ("Cycle", "phase_transition_rates"): ("Cycle", "transitions"),
        ("Cycle", "phase_durations"): ("Cycle", "durations"),
        ("Cycle", "standard_asymmetric_division"): ("Cycle", "asymmetric_division"),
        ("PhaseDuration", "value"): ("PhaseDuration", "duration"),
        ("PhaseDuration", "index"): ("PhaseDuration", "phase"),
        ("PhaseTransition", "value"): ("PhaseTransition", "rate"),
        ("PhaseTransition", "start_index"): ("PhaseTransition", "start"),
        ("PhaseTransition", "end_index"): ("PhaseTransition", "end"),
    }
    removed = {
        ("FieldOptions", "calculate_gradients"), ("ExternalInput", "folder"), ("Substrate", "ID"),
        ("Save", "legacy_data"), ("Options", "legacy_cell_defaults_copy"),
        ("Options", "legacy_random_points_on_sphere_in_divide"),
    }
    for row in rows:
        field = tuple(row["old_schema_field"].split("."))
        assert row["new_schema_field_or_conversion"] and row["migration_policy"]
        for column in ("prepared_input_witness", "behavioral_witness"):
            case = row[column]
            if field in retired:
                assert field[1] not in FIELDS.get(field[0], {}), row
            elif field[0] not in active:
                assert case == "test_python_parity[Study]"
            else:
                if field == ("BasalTraction", "initial_pN"):
                    assert ("BasalTraction", "initial_pn") in supplied[case], row
                elif field[0] == "Domain":
                    # The old planar z bounds were ignored. The prepared baseline
                    # witnesses the resulting z bounds and all three mesh spacings.
                    axis = field[1][0]
                    key = axis if "_" in field[1] and axis in "xyz" else "spacing"
                    if key == "z" and ("Domain", "thickness") in supplied[case]:
                        key = "thickness"
                    assert ("Domain", key) in supplied[case], row
                elif field[0] == "CellPositions":
                    key = "filename" if field[1] in {"type", "folder"} else field[1]
                    assert ("InitialPopulation", key) in supplied[case], row
                elif field[0] in {"UserParameter", "UserParameterEntry"}:
                    # These witnesses supplied the former number_of_cells control.
                    assert ("InitialPopulation", "random_per_type") in supplied[case], row
                elif field in removed:
                    assert field[1] not in FIELDS.get(field[0], {}), row
                else:
                    target = ("CellTraits" if field[0] == "Phenotype" else field[0], field[1].lower())
                    assert relocated.get(field, target) in supplied[case], row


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
