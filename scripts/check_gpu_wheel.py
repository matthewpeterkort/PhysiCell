"""Simulate twice using a wheel installed in a clean Python environment."""

from pathlib import Path
from tempfile import TemporaryDirectory

import physicell_api as api
from physicell import Model


def wheel_model():
    return Model.from_object(
        api.ModelT(
            domain=api.DomainT(
                xMin=-100, xMax=100, yMin=-100, yMax=100, zMin=-100, zMax=100, dx=20, dy=20, dz=20, use2D=True
            ),
            overall=api.OverallT(
                maxTime=0.1,
                dtDiffusion=0.01,
                dtMechanics=0.1,
                dtPhenotype=6,
                timeUnits="min",
                spaceUnits="micron",
            ),
            microenvironmentSetup=api.MicroenvironmentT(
                substrates=[
                    api.SubstrateT(
                        name="nutrient",
                        units="dimensionless",
                        initialCondition=1,
                        physicalParameterSet=api.PhysicalT(diffusionCoefficient=0, decayRate=0),
                    ),
                ]
            ),
            cellDefinitions=[api.CellDefinitionT(name="default", id=0, phenotype=api.PhenotypeT())],
            userParameters=[
                api.UserParameterEntryT(
                    key="number_of_cells",
                    value=api.UserParameterT(type="int", value="5"),
                )
            ],
            options=api.OptionsT(randomSeed="42"),
        )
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
