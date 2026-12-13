"""Generate the synthetic tissue and time-zero dose for model.yaml."""

import math
import random
from collections.abc import Sequence
from itertools import product
from pathlib import Path

INPUTS = Path("output/glioblastoma/input")


def prepare(directory: Path = INPUTS, *, marker_map: Sequence[Sequence[float]] | None = None) -> None:
    if marker_map is not None and (len(marker_map) != 8000 or any(len(row) != 3 for row in marker_map)):
        raise ValueError("Expected 8,000 sites with EGFR, IL13 and HER2 values")
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(17)
    radius = (3 * 2494 / (4 * math.pi)) ** (1 / 3)

    # Always consume the same draws so switching maps preserves oncoprotein and dose positions.
    profiles = [tuple(rng.randint(0, 100) for _ in range(3)) for _ in range(100 * 80)]
    if marker_map is not None:
        profiles = marker_map
    with (directory / "tumor.csv").open("w", encoding="ascii", newline="") as cells:
        cells.write("x,y,z,type,custom:oncoprotein,custom:EGFR_antigen_level,"
                    "custom:IL13_antigen_level,custom:HER2_antigen_level\n")
        for layer in range(10):
            for index, (egfr, il13, her2) in enumerate(profiles):
                x = (index % 100 - 49.5) * 1.5 * radius
                y = (index // 100 - 39.5) * 1.5 * radius
                z = (layer - 4.5) * 1.5 * radius
                oncoprotein = max(0, rng.gauss(1, 0.25))
                cells.write(f"{x:.8f},{y:.8f},{z:.8f},cancer cell,{oncoprotein:.9f},{egfr},{il13},{her2}\n")

    # Occupy 300 distinct sites near the center and mix the three CAR types.
    sites = sorted((x*x + y*y + z*z, x, y, z) for x, y, z in product(range(-5, 6), repeat=3))[:300]
    rng.shuffle(sites)
    with (directory / "dose.csv").open("w", encoding="ascii", newline="") as dose:
        dose.write("x,y,z,type\n")
        for index, (_, x, y, z) in enumerate(sites):
            target = ("IL13", "EGFR", "HER2")[index // 100]
            dose.write(f"{x * 9},{y * 9},{z * 9},immune cell {target}\n")


if __name__ == "__main__":
    prepare()
