"""Build the glioblastoma experiment."""

from pathlib import Path

import physicell as pc


def build_model() -> pc.Model:
    car_t = pc.CellProfile(
        custom_data={"oncoprotein": pc.CustomDatum(value=0.0)},
        death=[pc.Death(model="necrosis", rate=0)],
        motility=pc.Motility(
            speed=1,
            persistence_time=10,
            enabled=True,
            chemotaxis=pc.Chemotaxis(substrate="immunostimulatory_factor"),
        ),
        volume=pc.CellVolume(total=2494, nuclear=540),
        mechanics=pc.Mechanics(cell_cell_adhesion_strength=0, cell_cell_repulsion_strength=50),
        secretion={
            "oxygen": pc.Secretion(uptake=1),
            "immunostimulatory_factor": pc.Secretion(rate=0),
        },
        interactions=pc.CellInteractions(attack_duration=60, attack={"cancer_cell": 2}),
    )

    death_volume_rates = pc.DeathParameters(
        lysed_fluid_change_rate=0,
        cytoplasmic_biomass_change_rate=0.0166667,
        nuclear_biomass_change_rate=0.00583333,
    )

    return pc.Model(
        input_root=Path(__file__).resolve().parent,
        domain=pc.Domain(x=[-900, 900], y=[-750, 750], z=[-80, 80], spacing=20),
        overall=pc.Overall(max_time=30240),
        options=pc.Options(
            virtual_wall_at_domain_edge=True,
            automated_spring_adhesions=False,
            seed=17,
        ),
        save=pc.Save(
            folder="output/glioblastoma/run",
            full_data=pc.FullData(interval=1440, enabled=True),
        ),
        substrates={
            "oxygen": pc.Substrate(
                units="mmHg",
                initial_condition=78,
                diffusion_coefficient=100000,
                decay_rate=0.1,
                boundary=pc.FixedBoundary(enabled=True, value=78),
            ),
            "immunostimulatory_factor": pc.Substrate(diffusion_coefficient=1000, decay_rate=0.016),
        },
        cell_profiles={"car_t": car_t},
        cells={
            "cancer_cell": pc.Cell(
                custom_data={
                    "oncoprotein": pc.CustomDatum(value=1.0),
                    "egfr_antigen_level": pc.CustomDatum(value=0.0),
                    "il13_antigen_level": pc.CustomDatum(value=0.0),
                    "her2_antigen_level": pc.CustomDatum(value=0.0),
                },
                cycle=pc.Cycle(model="live", transitions=[pc.PhaseTransition(rate=0)]),
                death=[
                    pc.Death(
                        model="apoptosis",
                        parameters=death_volume_rates,
                        durations=[pc.PhaseDuration(fixed_duration=True, duration=240)],
                        rate=0,
                    ),
                    pc.Death(
                        model="necrosis",
                        parameters=death_volume_rates,
                        durations=[
                            pc.PhaseDuration(fixed_duration=True),
                            pc.PhaseDuration(fixed_duration=True, phase=1, duration=86400),
                        ],
                        rate=0.002777777777777778,
                    ),
                ],
                volume=pc.CellVolume(
                    total=4239.8,
                    nuclear=918.0,
                    cytoplasmic_biomass_change_rate=0.0045,
                    nuclear_biomass_change_rate=0.0055,
                ),
                mechanics=pc.Mechanics(cell_cell_adhesion_strength=2),
                motility=pc.Motility(
                    speed=0.25,
                    persistence_time=5,
                    migration_bias=0.5,
                    chemotaxis=pc.Chemotaxis(enabled=False, substrate="immunostimulatory_factor"),
                ),
                secretion={
                    "oxygen": pc.Secretion(target=38, uptake=10),
                    "immunostimulatory_factor": pc.Secretion(rate=10, target=1),
                },
            ),
            "immune_cell_egfr": pc.Cell(parent="cancer_cell", profile="car_t"),
            "immune_cell_il13": pc.Cell(parent="cancer_cell", profile="car_t"),
            "immune_cell_her2": pc.Cell(parent="cancer_cell", profile="car_t"),
        },
        rules=[
            pc.Rule(
                cell="cancer_cell",
                signal=pc.Signal(kind="substrate", substrate="oxygen"),
                response="decreases",
                behavior=pc.Behavior(kind="necrosis"),
                limit=0,
                half_max=5,
                hill=4,
            ),
            pc.Rule(
                cell="cancer_cell",
                signal=pc.Signal(kind="damage"),
                response="increases",
                behavior=pc.Behavior(kind="apoptosis"),
                limit=0.1,
                half_max=1,
                hill=4,
            ),
        ],
        initial=pc.InitialPopulation(
            lattice=pc.CellLattice(
                cell_type="cancer_cell",
                counts=[100, 80, 10],
                origin_um=[-624.6437581856015, -498.453099966288, -56.78579619869104],
                spacing_um=[12.619065821931343, 12.619065821931343, 12.619065821931343],
                seed=17,
                custom_data={
                    "egfr_antigen_level": pc.LatticeDatum(
                        share_z=True,
                        uniform_integer=pc.UniformInteger(min=0, max=100),
                    ),
                    "il13_antigen_level": pc.LatticeDatum(
                        share_z=True,
                        uniform_integer=pc.UniformInteger(min=0, max=100),
                    ),
                    "her2_antigen_level": pc.LatticeDatum(
                        share_z=True,
                        uniform_integer=pc.UniformInteger(min=0, max=100),
                    ),
                    "oncoprotein": pc.LatticeDatum(gaussian=pc.Gaussian(mean=1, sigma=0.25, floor=0)),
                },
            ),
        ),
        insertions=[
            pc.Insertion(
                time=0,
                lattice=pc.CellLattice(
                    counts=[11, 11, 11],
                    origin_um=[-45, -45, -45],
                    spacing_um=[9, 9, 9],
                    nearest_center=True,
                    shuffle=True,
                    seed=17,
                    groups=[
                        pc.LatticeGroup(cell_type="immune_cell_il13", count=100),
                        pc.LatticeGroup(cell_type="immune_cell_egfr", count=100),
                        pc.LatticeGroup(cell_type="immune_cell_her2", count=100),
                    ],
                ),
            ),
        ],
    )


if __name__ == "__main__":
    result = build_model().simulate(output_dir="output/glioblastoma-python", snapshots=True)
    print(result.simulation_time, result.time_units, result.cell_count, "cells")
