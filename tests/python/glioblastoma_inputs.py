"""Build synthetic and reconstructed inputs for the glioblastoma model."""

import math
import random
from collections.abc import Sequence
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from physicell import Model

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/glioblastoma"


def prepare(directory: Path, *, marker_map: Sequence[Sequence[float]] | None = None) -> None:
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


CUTOFF = np.array([45, 55, 40])

# A row gives a common threshold, the number positive for any marker, and the
# counts for EGFR, IL13 and HER2. See examples/glioblastoma/README.md for the workbook and derivation.
COUNTS = np.array(
    [
        [40, 4231, 3027, 3911, 2960],
        [45, 3920, 2847, 3501, 2498],
        [50, 3629, 2662, 3082, 2157],
        [55, 3294, 2463, 2577, 1761],
        [60, 2945, 2261, 2105, 1323],
        [65, 2609, 2016, 1671, 965],
        [70, 2222, 1721, 1246, 648],
        [75, 1760, 1357, 842, 395],
        [80, 1310, 1003, 460, 208],
    ]
)


def marker_presence(image: np.ndarray) -> np.ndarray:
    """Read the mixed-tissue panel in Cartesian row order with X varying fastest."""
    if image.shape != (748, 1450, 3):
        raise ValueError("Expected the original 1450 × 748 RGB image from page 3")

    def weights(pixels, origin, width, sites):
        centers = origin + width * (np.arange(sites) + 0.5) / sites - 0.5
        w = np.exp(-0.5 * ((np.arange(pixels) - centers[:, None]) / 0.8) ** 2)
        return w / w.sum(axis=1, keepdims=True)

    x = weights(480, 10.5, 463, 100)
    y = weights(420, 37.5, 370, 80)
    samples = np.stack([y @ image[:420, :480, c] @ x.T for c in range(3)], axis=-1).reshape(-1, 3)
    # Initial cluster centers in bit order, with bits 1, 2 and 4 for EGFR, IL13 and HER2.
    palette = np.array(
        [
            [129, 129, 129],
            [0, 100, 180],
            [228, 16, 83],
            [135, 68, 155],
            [116, 122, 7],
            [3, 108, 120],
            [188, 66, 13],
            [136, 78, 104],
        ]
    )
    for _ in range(24):
        labels = ((samples[:, None] - palette) ** 2).sum(axis=-1).argmin(axis=1)
        if len(np.unique(labels)) != 8:
            raise ValueError("Missing marker classes in Figure 2")
        palette = np.stack([samples[labels == k].mean(axis=0) for k in range(8)])
    sites = labels.reshape(80, 100)[::-1].ravel().astype(np.uint8)
    if (
        sha256(sites.tobytes()).hexdigest()
        != "5885fbda18c7fb9dd6f976439e897ee9b832d2bb58e2d8302e22c01c9ff4108a"
    ):
        raise ValueError(
            "Marker layout differs from the reference. Extract the original JPEG without resizing."
        )
    return (sites[:, None] & [1, 2, 4]) != 0


def match_union(selected, previous, ranks, target, rng):
    """Move one marker at a time between sites to preserve the three marginal counts."""
    gap = selected.any(axis=1).sum() - target
    while gap:
        before = abs(gap)
        for j in rng.permutation(3):
            degree = selected.sum(axis=1)
            # To shrink the union, move a single positive to an already positive site.
            # To grow it, move one marker from a multi-positive site to a negative site.
            donors = np.flatnonzero(selected[:, j] & ((degree == 1) if gap > 0 else (degree > 1)))
            available = previous[:, j] & ~selected[:, j]
            recipients = np.flatnonzero(available & ((degree > 0) if gap > 0 else (degree == 0)))
            n = min(abs(gap), len(donors), len(recipients))
            if n:
                selected[donors[np.argsort(ranks[donors, j])[:n]], j] = False
                selected[recipients[np.argsort(-ranks[recipients, j])[:n]], j] = True
                gap = selected.any(axis=1).sum() - target
                if gap == 0:
                    return
        if abs(gap) >= before:
            raise ValueError("Cannot satisfy the joint marker counts")


def estimate_levels(present: np.ndarray) -> np.ndarray:
    """Assign bin midpoints with a fixed seed independent of the simulation seed."""
    rng = np.random.default_rng(1801)
    ranks = rng.random(present.shape)
    previous = present
    levels = np.zeros_like(ranks)
    for threshold, total, *counts in COUNTS:
        selected = np.zeros_like(present)
        targets = np.where(CUTOFF > threshold, present.sum(axis=0), counts)
        for j, size in enumerate(targets):
            candidates = np.flatnonzero(previous[:, j])
            selected[candidates[np.argsort(-ranks[candidates, j])[:size]], j] = True
        if threshold >= CUTOFF.max():
            match_union(selected, previous, ranks, total, rng)
        if not np.array_equal(selected.sum(axis=0), targets):
            raise ValueError(f"Marker counts disagree at threshold {threshold}")
        levels[selected] = threshold + 2.5 if threshold < 80 else 90
        previous = selected
    return levels


def write_model(directory: Path, levels: np.ndarray, schedule: str, seed: int) -> None:
    inputs = directory / "input"
    if schedule == "shuffled":
        levels = np.random.default_rng(1701).permutation(levels)
    prepare(inputs, marker_map=levels.tolist())
    model = Model.from_yaml(EXAMPLE / "model.yaml", input_root=Path.cwd(), seed=seed)
    model.settings["initial_conditions"]["cell_positions"] = dict(enabled=True, type="csv", filename=inputs / "tumor.csv")
    model.settings["save"]["folder"] = str(directory / "run")
    model.settings["cell_insertions"] = [{"time": 0, "positions": str(inputs / "dose.csv")}]
    if schedule == "sequential":
        header, *rows = (inputs / "dose.csv").read_text().splitlines()
        model.settings["cell_insertions"] = []
        for marker, minute in (("IL13", 0), ("HER2", 10080), ("EGFR", 20160)):
            group = [r for r in rows if r.endswith("immune cell " + marker)]
            if len(group) != 100:
                raise ValueError(f"Expected 100 CAR T cells for {marker}")
            dose = inputs / f"{marker}.csv"
            dose.write_text("\n".join([header, *group]) + "\n")
            model.settings["cell_insertions"].append({"time": minute, "positions": str(dose)})
    (directory / "model.yaml").write_text(model.to_yaml())
