"""Check the spherical input generator without a GPU."""

from hashlib import sha256
from itertools import product
from math import sqrt

import pytest

from tools.models.generate_lattice import generate_lattice_csv


@pytest.mark.parametrize("count", [1, 2, 6, 7, 8, 18, 33, 257, 3001])
def test_partial_shells_keep_coordinate_order(tmp_path, count):
    reference = sorted((x * x + y * y + z * z, x, y, z) for x, y, z in product(range(-10, 11), repeat=3))
    path = tmp_path / "cells.csv"
    radius = generate_lattice_csv(path, count, 13)
    assert radius == 13 * sqrt(reference[count - 1][0])
    expected = "x,y,z,type\n" + "".join(
        f"{x * 13},{y * 13},{z * 13},spheroid\n" for _, x, y, z in reference[:count]
    )
    assert path.read_bytes() == expected.encode("ascii")


def test_million_cell_reference(tmp_path):
    path = tmp_path / "cells.csv"
    generate_lattice_csv(path, 1_000_000)
    assert (
        sha256(path.read_bytes()).hexdigest()
        == "4d219441b6d2d15e2d8f09376e9a8bb13b59444271fbf6a24f7859bd78a2f547"
    )


@pytest.mark.parametrize(("population", "spacing"), [(0, 16), (-1, 16), (1, 0), (1, 0.5)])
def test_invalid_dimensions(tmp_path, population, spacing):
    path = tmp_path / "cells.csv"
    with pytest.raises(ValueError):
        generate_lattice_csv(path, population, spacing)
    assert not path.exists()
