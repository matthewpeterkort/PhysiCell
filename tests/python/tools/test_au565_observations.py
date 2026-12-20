from pathlib import Path

import pytest

from examples.flat_well.au565_observations import observations


def test_au565_observations_keep_doses_replicates_and_missing_values(tmp_path: Path):
    (tmp_path / "concentrations.csv").write_text("drug,,\ngemcitabine,0,2.5\n")
    for replicate in range(1, 4):
        (tmp_path / f"Gemcitabine{replicate}.csv").write_text("time,trial1,trial2\n0,25,50\n1.5,50,75\n")
        population = "2," if replicate == 2 else "2,4"
        (tmp_path / f"Gemcitabine{replicate}_pop.csv").write_text(f"time,trial1,trial2\n0,1,1\n1.5,{population}\n")

    rows = list(observations(tmp_path))

    assert rows[0] == (1, 0, 0, 1, 0.25, 0.75, 0.25)
    assert rows[3] == (1, 2.5, 90, 4, 0.75, 1, 3)
    assert rows[7] == (2, 2.5, 90, None, 0.75, None, None)
    assert len(rows) == 12

    phase = tmp_path / "Gemcitabine1.csv"
    phase.write_text(phase.read_text().replace("1.5,", "1,"))
    with pytest.raises(ValueError, match="observation times differ"):
        list(observations(tmp_path))
