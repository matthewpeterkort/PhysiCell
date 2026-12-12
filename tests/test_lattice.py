"""Check the spherical input generator without a GPU."""

from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.spheroid.lattice import generate_lattice_csv


class LatticeTest(unittest.TestCase):
    def test_partial_shells_keep_coordinate_order(self):
        reference = sorted((x*x + y*y + z*z, x, y, z)
                           for x, y, z in product(range(-10, 11), repeat=3))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cells.csv"
            for count in (1, 2, 6, 7, 8, 18, 33, 257, 3001):
                with self.subTest(count=count):
                    radius = generate_lattice_csv(path, count, 13)
                    self.assertEqual(radius, 13 * sqrt(reference[count - 1][0]))
                    expected = "x,y,z,type\n" + "".join(
                        f"{x*13},{y*13},{z*13},spheroid\n" for _, x, y, z in reference[:count]
                    )
                    self.assertEqual(path.read_bytes(), expected.encode("ascii"))

    def test_million_cell_reference(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cells.csv"
            generate_lattice_csv(path, 1_000_000)
            self.assertEqual(sha256(path.read_bytes()).hexdigest(),
                             "4d219441b6d2d15e2d8f09376e9a8bb13b59444271fbf6a24f7859bd78a2f547")

    def test_invalid_dimensions(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cells.csv"
            for population, spacing in ((0, 16), (-1, 16), (1, 0), (1, 0.5)):
                with self.assertRaises(ValueError):
                    generate_lattice_csv(path, population, spacing)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
