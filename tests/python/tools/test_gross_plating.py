import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from physicell.study import WellStudy
from physicell.study_profiles import fingerprint

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "flat_well"


@pytest.mark.parametrize("target_sites", [None, 4])
def test_gross_plating_survives_export_and_resolves_for_matched_wells(tmp_path, target_sites):
    source = tmp_path / "plate-map"
    source.mkdir()
    (source / "concentrations.csv").write_text("Gemcitabine,0,30\n")
    plating = tmp_path / "cells at plating.csv"
    plating.write_bytes((EXAMPLE / "study_cells.csv").read_bytes())
    destination = tmp_path / "exports"
    destination.mkdir()
    output = destination / "study.yaml"

    command = [sys.executable, str(EXAMPLE / "gross_study.py"), str(source), str(output),
               "--well", "R1-T2", "--plating-cells", str(plating)]
    if target_sites is not None:
        command.extend(("--apoptosis-target-sites", str(target_sites)))
    subprocess.run(command, check=True)

    study = WellStudy.from_yaml(output)
    assert study.protocol.plated_cells == 4
    assert study.protocol.treatment_min == 1440
    assert [e.time_min for e in study.protocol.exchanges] == [1440, 4320]
    cases = list(study.resolve())
    assert {case.well.name for case in cases} == {"R1-T1", "R1-T2"}
    assert len(cases) == 4
    for case in cases:
        settings = yaml.safe_load(case.model.to_yaml())
        positions = settings["initial_conditions"]["cell_positions"]
        assert positions["enabled"] and positions["filename"] == str(plating)
        assert case.inputs[str(plating)] == fingerprint(plating)
        phenotype = settings["cell_definitions"][0]["phenotype"]
        apoptosis = phenotype["intracellular_chemistry"]["intrinsic_apoptosis"]
        if target_sites is None:
            assert apoptosis["mode"] == "observe"
            assert "target_sites" not in apoptosis
        else:
            assert apoptosis["mode"] == "last_site_cleavage"
            assert int(apoptosis["target_sites"]) == target_sites
