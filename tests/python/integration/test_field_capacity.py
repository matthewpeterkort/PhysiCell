"""Substrate capacity and buffer capacity are independent."""

import pytest
from physicell import Snapshot
from resident_cases import ROOT, launch, read_model, write_model


@pytest.mark.gpu
def test_many_fields_leave_the_buffer_component_limit_independent(tmp_path):
    model = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    fields = model["microenvironment_setup"]["substrates"]
    fields.extend(dict(fields[0], name=f"solute{i}", ID=i, units="mM") for i in range(1, 36))
    model["overall"]["max_time"] = 1
    model["buffer_model"] = dict(
        acid_field="solute1", initial_ph=7, water_p_kw=14,
        components=[dict(name=f"b{i}", kind="closed", pka=7, total_mM=1) for i in range(8)],
    )
    path = tmp_path / "wide.yaml"
    write_model(model, path)
    out = tmp_path / "output"
    cli = ROOT / "project_gpu"
    result = launch(cli, path, "--run-dir", out, "--snapshots", "on")
    assert result.returncode == 0, result.stderr + result.stdout
    frame = Snapshot(out / "final.json")
    assert [field.name for field in frame.substrates] == [field["name"] for field in fields]

    model["buffer_model"]["components"].append(dict(name="extra", kind="closed", pka=7, total_mM=1))
    write_model(model, path)
    rejected = launch(cli, "--validate", path)
    assert rejected.returncode and "At most eight buffer components" in rejected.stderr
