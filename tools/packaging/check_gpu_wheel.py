"""Simulate twice using a wheel installed in a clean Python environment."""

from pathlib import Path
from tempfile import TemporaryDirectory

import physicell as pc


def wheel_model():
    return pc.Model(
        domain=pc.Domain(x=[-100, 100], y=[-100, 100], spacing=20, thickness=20),
        overall=pc.Overall(
            max_time=0.1,
            dt_diffusion=0.01,
            dt_mechanics=0.1,
            dt_phenotype=6,
            time_units="min",
            space_units="micron",
        ),
        substrates={
            "nutrient": pc.Substrate(
                units="dimensionless", initial_condition=1, diffusion_coefficient=0, decay_rate=0,
            ),
        },
        cells={"default": pc.Cell(id=0)},
        initial=pc.InitialPopulation(random_per_type=5),
        options=pc.Options(seed=42),
    )


def main():
    model = wheel_model()
    with TemporaryDirectory() as directory:
        for label in ("first", "second"):
            output = Path(directory) / label
            result = model.simulate(output_dir=output, snapshots=True)
            assert result.simulation_time >= model.duration
            assert result.cell_count == 5
            assert result.final_snapshot is not None
            assert (output / "model.bin").read_bytes() == model.to_bytes()


if __name__ == "__main__":
    main()
