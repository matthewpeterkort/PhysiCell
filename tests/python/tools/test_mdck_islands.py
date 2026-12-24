"""CPU checks of S1 preparation using synthetic images and loads only."""

import hashlib
import json
from copy import deepcopy
from io import BytesIO
from math import pi
from zipfile import ZipFile

import numpy as np
import pytest
import tifffile
import yaml

from examples.epithelial_mechanics.mdck_islands import experiment as s1

ORIGIN = dict(density="high", island="island01", source="synthetic test",
              method="analytic fixture", uncertainty="no measurement")
DISK = dict(center_x_um=95.0, center_y_um=105.0, radius_um=70.0)


def test_matched_development_inputs(tmp_path, monkeypatch):
    y, x = np.mgrid[:320, :320]
    mask = (x - 161)**2 + (y - 150)**2 <= 92**2
    phase = np.where(mask, 1600, 1000).astype(np.uint16)
    for cx, cy in [(130, 150), (185, 150), (175, 185), (165, 115)]:
        phase[(x - cx)**2 + (y - cy)**2 <= 9**2] = 500
    archive = tmp_path / "synthetic.zip"
    with ZipFile(archive, "w") as data:
        for name, image in [("domain", mask.astype(np.uint8)), ("c2_island01", phase)]:
            # A blank later frame must have no effect on the opening.
            frames = np.stack([image, np.zeros_like(image)])
            stream = BytesIO()
            tifffile.imwrite(stream, frames)
            data.writestr(f"high/island01/{name}.tif", stream.getvalue())
    spec = s1.experiment()
    spec["sources"]["files"]["high"] = dict(
        name=archive.name, bytes=archive.stat().st_size,
        md5=hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest())
    monkeypatch.setattr(s1, "experiment", lambda path: spec)

    def prepare(name, *controls):
        output = tmp_path / f"{name}.yaml"
        s1.main([str(tmp_path), "high", "island01", "17", str(output), *controls])
        return yaml.safe_load(output.read_text())

    baseline = prepare("baseline")
    pixel = spec["observation"]["pixel_um"]
    disk = baseline["plate_surface"]["coating_disk"]
    assert float(disk["center_x_um"]) == pytest.approx(162 * pixel)
    assert float(disk["center_y_um"]) == pytest.approx(151 * pixel)
    assert float(disk["radius_um"]) == pytest.approx(pixel * np.sqrt(mask.sum() / pi))
    rows = baseline["initial_conditions"]["cell_positions"]["cells"]
    assert len(rows) > 1 and all("plate_traction_pN" not in row for row in rows)
    for cell in baseline["cell_definitions"]:
        assert cell["phenotype"]["spreading"]["traction"]["initial_pN"] == "equilibrium"

    coating = tmp_path / "geometry.yaml"
    coating.write_text(yaml.safe_dump(dict(ORIGIN, coating_disk=DISK)))
    loads = tmp_path / "loads.yaml"
    entries = [dict(position_um=row["position_um"], plate_traction_pN=i) for i, row in enumerate(rows)]
    loads.write_text(yaml.safe_dump(dict(ORIGIN, time_min=0, opening_loads=entries)))
    for name, use_disk, use_load in [("disk", True, False), ("load", False, True), ("joint", True, True)]:
        expected = deepcopy(baseline)
        controls = []
        if use_disk:
            controls.extend(["--coating", str(coating)])
            expected["plate_surface"]["coating_disk"].update({k: str(v) for k, v in DISK.items()})
        if use_load:
            controls.extend(["--opening-loads", str(loads)])
            for i, row in enumerate(expected["initial_conditions"]["cell_positions"]["cells"]):
                row["plate_traction_pN"] = str(i)
        assert prepare(name, *controls) == expected
    headers = (tmp_path / "joint.yaml").read_text().splitlines()[:2]
    for line, path in zip(headers, (coating, loads), strict=True):
        metadata = json.loads(line.split(" ", 2)[2])
        assert metadata.items() >= ORIGIN.items()
        assert metadata["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("option", ["--coating", "--opening-loads"])
def test_measurement_controls_exclude_reserve_and_other_experiments(option, tmp_path, capsys):
    def rejected(island, *extra):
        with pytest.raises(SystemExit):
            s1.main([str(tmp_path), "low", island, "17", "out.yaml", option, "unused.yaml", *extra])
        return capsys.readouterr().err

    assert "development islands" in rejected("island04")
    assert "baseline experiment" in rejected("island01", "--experiment", f"{s1.EXPERIMENT}#half_step")


@pytest.mark.parametrize("change", [
    {"density": "low"}, {"island": "island02"}, {"source": ""}, {"uncertainty": " "},
    {"method": None}, {"time_min": 10}, {"opening_loads": None}, {"contractile_strain": 1},
])
def test_missing_or_mismatched_evidence(tmp_path, change):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({**ORIGIN, "time_min": 0, "opening_loads": [], **change}))
    with pytest.raises(ValueError):
        s1.read_measurement(path, "high", "island01", "opening_loads")


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_invalid_cell_load(value):
    cell = dict(position_um=[1, 2, 0])
    with pytest.raises(ValueError, match="plate_traction_pN"):
        s1.apply_opening_loads([cell], [dict(cell, plate_traction_pN=value)])


def test_loads_require_matching_registered_positions():
    cells = [dict(position_um=[x, 2, 0]) for x in (1, 3)]
    loads = [dict(cell, plate_traction_pN=0) for cell in cells]
    with pytest.raises(ValueError, match="registered cell"):
        s1.apply_opening_loads(cells, loads[:1])
    with pytest.raises(ValueError, match="position"):
        s1.apply_opening_loads(cells, loads[::-1])
