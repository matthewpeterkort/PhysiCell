"""Simulate twice using a wheel installed in a clean Python environment."""

from pathlib import Path
from tempfile import TemporaryDirectory

from physicell import CellType, Domain, InitialConditions, Model, Substrate, TimeSettings


def main():
    model = Model(
        domain=Domain(use_2d=True),
        time=TimeSettings(duration=0.1),
        substrates=[Substrate(name="nutrient", initial_concentration=1)],
        cell_types=[CellType(name="default", id=0)],
        initial_conditions=InitialConditions(cells_per_type=5),
        seed=42,
    )

    with TemporaryDirectory() as directory:
        for label in ("first", "second"):
            output = Path(directory) / label
            result = model.simulate(output_dir=output, snapshots=True)
            assert result.simulation_time >= model.duration
            assert result.cell_count == 5
            assert result.final_snapshot is not None
            assert (output / "model.yaml").is_file()


if __name__ == "__main__":
    main()
