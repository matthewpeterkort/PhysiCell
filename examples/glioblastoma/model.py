"""Build the glioblastoma experiment."""

from pathlib import Path

import physicell_api as api
from physicell import Model


def build_model() -> Model:
    car_t = api.CellProfile(
        custom_data={"oncoprotein": api.CustomDatum(value=0.0)},
        death=[api.Death(model="necrosis", rate=0)],
        motility=api.Motility(
            speed=1,
            persistence_time=10,
            enabled=True,
            chemotaxis=api.Chemotaxis(substrate="immunostimulatory_factor"),
        ),
        volume=api.CellVolume(total=2494, nuclear=540),
        mechanics=api.Mechanics(cell_cell_adhesion_strength=0, cell_cell_repulsion_strength=50),
        secretion={
            "oxygen": api.Secretion(uptake=1),
            "immunostimulatory_factor": api.Secretion(rate=0),
        },
        interactions=api.CellInteractions(attack_duration=60, attack={"cancer_cell": 2}),
    )

    death_volume_rates = api.DeathParameters(
        lysed_fluid_change_rate=0,
        cytoplasmic_biomass_change_rate=0.0166667,
        nuclear_biomass_change_rate=0.00583333,
    )

    config = api.Model(
        domain=api.Domain(x=[-900, 900], y=[-750, 750], z=[-80, 80], spacing=20),
        overall=api.Overall(max_time=30240),
        options=api.Options(
            virtual_wall_at_domain_edge=True,
            automated_spring_adhesions=False,
            seed=17,
        ),
        save=api.Save(
            folder="output/glioblastoma/run",
            full_data=api.FullData(interval=1440, enabled=True),
        ),
        substrates={
            "oxygen": api.Substrate(
                units="mmHg",
                initial_condition=78,
                diffusion_coefficient=100000,
                decay_rate=0.1,
                boundary=api.FixedBoundary(enabled=True, value=78),
            ),
            "immunostimulatory_factor": api.Substrate(diffusion_coefficient=1000, decay_rate=0.016),
        },
        cell_profiles={"car_t": car_t},
        cells={
            "cancer_cell": api.Cell(
                custom_data={
                    "oncoprotein": api.CustomDatum(value=1.0),
                    "egfr_antigen_level": api.CustomDatum(value=0.0),
                    "il13_antigen_level": api.CustomDatum(value=0.0),
                    "her2_antigen_level": api.CustomDatum(value=0.0),
                },
                cycle=api.Cycle(model="live", transitions=[api.PhaseTransition(rate=0)]),
                death=[
                    api.Death(
                        model="apoptosis",
                        parameters=death_volume_rates,
                        durations=[api.PhaseDuration(fixed_duration=True, duration=240)],
                        rate=0,
                    ),
                    api.Death(
                        model="necrosis",
                        parameters=death_volume_rates,
                        durations=[
                            api.PhaseDuration(fixed_duration=True),
                            api.PhaseDuration(fixed_duration=True, phase=1, duration=86400),
                        ],
                        rate=0.002777777777777778,
                    ),
                ],
                volume=api.CellVolume(
                    total=4239.8,
                    nuclear=918.0,
                    cytoplasmic_biomass_change_rate=0.0045,
                    nuclear_biomass_change_rate=0.0055,
                ),
                mechanics=api.Mechanics(cell_cell_adhesion_strength=2),
                motility=api.Motility(
                    speed=0.25,
                    persistence_time=5,
                    migration_bias=0.5,
                    chemotaxis=api.Chemotaxis(enabled=False, substrate="immunostimulatory_factor"),
                ),
                secretion={
                    "oxygen": api.Secretion(target=38, uptake=10),
                    "immunostimulatory_factor": api.Secretion(rate=10, target=1),
                },
            ),
            "immune_cell_egfr": api.Cell(parent="cancer_cell", profile="car_t"),
            "immune_cell_il13": api.Cell(parent="cancer_cell", profile="car_t"),
            "immune_cell_her2": api.Cell(parent="cancer_cell", profile="car_t"),
        },
        rules=[
            api.Ruleset(
                rows=[
                    api.Rule(
                        cell="cancer_cell",
                        signal=api.Signal(kind="substrate", substrate="oxygen"),
                        response="decreases",
                        behavior=api.Behavior(kind="necrosis"),
                        limit=0,
                        half_max=5,
                        hill=4,
                    ),
                    api.Rule(
                        cell="cancer_cell",
                        signal=api.Signal(kind="damage"),
                        response="increases",
                        behavior=api.Behavior(kind="apoptosis"),
                        limit=0.1,
                        half_max=1,
                        hill=4,
                    ),
                ],
            ),
        ],
        initial=api.InitialPopulation(
            lattice=api.CellLattice(
                cell_type="cancer_cell",
                counts=[100, 80, 10],
                origin_um=[-624.6437581856015, -498.453099966288, -56.78579619869104],
                spacing_um=[12.619065821931343, 12.619065821931343, 12.619065821931343],
                seed=17,
                custom_data={
                    "egfr_antigen_level": api.LatticeDatum(
                        share_z=True,
                        uniform_integer=api.UniformInteger(min=0, max=100),
                    ),
                    "il13_antigen_level": api.LatticeDatum(
                        share_z=True,
                        uniform_integer=api.UniformInteger(min=0, max=100),
                    ),
                    "her2_antigen_level": api.LatticeDatum(
                        share_z=True,
                        uniform_integer=api.UniformInteger(min=0, max=100),
                    ),
                    "oncoprotein": api.LatticeDatum(gaussian=api.Gaussian(mean=1, sigma=0.25, floor=0)),
                },
            ),
        ),
        insertions=[
            api.Insertion(
                time=0,
                lattice=api.CellLattice(
                    counts=[11, 11, 11],
                    origin_um=[-45, -45, -45],
                    spacing_um=[9, 9, 9],
                    nearest_center=True,
                    shuffle=True,
                    seed=17,
                    groups=[
                        api.LatticeGroup(cell_type="immune_cell_il13", count=100),
                        api.LatticeGroup(cell_type="immune_cell_egfr", count=100),
                        api.LatticeGroup(cell_type="immune_cell_her2", count=100),
                    ],
                ),
            ),
        ],
        native_names=api.NativeNames(
            custom_data={
                "egfr_antigen_level": "EGFR_antigen_level",
                "il13_antigen_level": "IL13_antigen_level",
                "her2_antigen_level": "HER2_antigen_level",
            },
            cells={
                "cancer_cell": "cancer cell",
                "immune_cell_egfr": "immune cell EGFR",
                "immune_cell_il13": "immune cell IL13",
                "immune_cell_her2": "immune cell HER2",
            },
            substrates={"immunostimulatory_factor": "immunostimulatory factor"},
        ),
    )
    return Model.from_object(config, input_root=Path(__file__).resolve().parent)


if __name__ == "__main__":
    result = build_model().simulate(output_dir="output/glioblastoma-python", snapshots=True)
    print(result.simulation_time, result.time_units, result.cell_count, "cells")
