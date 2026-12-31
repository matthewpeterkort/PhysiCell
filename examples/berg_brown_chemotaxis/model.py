"""Build the M2 Berg and Brown reduced run-and-tumble configuration.

Every numeric value here is a labeled modeling placeholder or numerical
convention, not a measurement from Berg and Brown (1972), Nature
239(5374):500-504, doi:10.1038/239500a0. See README.md for the assumptions.
"""

from pathlib import Path

import physicell as pc


def build_model() -> pc.Model:
    return pc.Model(
        input_root=Path(__file__).resolve().parent,
        domain=pc.Domain(x=[-100, 100], y=[-100, 100], z=[-100, 100], spacing=20),
        overall=pc.Overall(
            max_time=0.05,
            dt_diffusion=0.0001,
            dt_mechanics=0.0001,
            dt_phenotype=0.001,
        ),
        options=pc.Options(automated_spring_adhesions=False, seed=17),
        save=pc.Save(
            folder="output/berg_brown_chemotaxis",
            full_data=pc.FullData(interval=0.01, enabled=True),
        ),
        substrates={
            "attractant": pc.Substrate(
                initial_condition=1,
                diffusion_coefficient=1000000,
                faces={
                    "ymin": pc.BoundaryFace(enabled=True, value=2),
                    "ymax": pc.BoundaryFace(enabled=True, value=0),
                },
            ),
        },
        cells={
            "bacterium": pc.Cell(
                cycle=pc.Cycle(model="live", transitions=[pc.PhaseTransition(rate=0)]),
                death=[
                    pc.Death(model="apoptosis", rate=0),
                    pc.Death(model="necrosis"),
                ],
                mechanics=pc.Mechanics(
                    cell_cell_adhesion_strength=0,
                    cell_cell_repulsion_strength=0,
                    attachment_elastic_constant=0,
                ),
                motility=pc.Motility(
                    enabled=True,
                    speed=1200,
                    persistence_time=0.0166667,
                    temporal_chemotaxis=pc.TemporalChemotaxis(
                        substrate="attractant",
                        half_saturation=1,
                        adaptation_time=0.05,
                        tumble_response=2,
                        # Reduced-model choice: start adapted to the uniform C=1
                        # field (fixed point f(C)=0.5), removing the uniform
                        # adaptation transient.
                        initial_adaptation=0.5,
                    ),
                ),
            ),
        },
        initial=pc.InitialPopulation(
            lattice=pc.CellLattice(
                cell_type="bacterium",
                counts=[5, 5, 5],
                origin_um=[-20, -20, -20],
                spacing_um=[10, 10, 10],
                nearest_center=True,
                shuffle=True,
                seed=17,
            ),
        ),
    )
