"""Build the extended tumor–immune experiment."""

from pathlib import Path

import physicell_api as api
from physicell import Model


def build_model() -> Model:
    immune = api.CellProfile(
        death=[api.Death(model="apoptosis", rate=7.2e-05), api.Death(model="necrosis", rate=0)],
        mechanics=api.Mechanics(cell_cell_adhesion_strength=0.0),
    )

    death_volume_rates = api.DeathParameters(
        lysed_fluid_change_rate=0,
        cytoplasmic_biomass_change_rate=0.0166667,
        nuclear_biomass_change_rate=0.00583333,
    )

    config = api.Model(
        domain=api.Domain(x=[-750, 750], y=[-750, 750], thickness=20, spacing=20),
        overall=api.Overall(max_time=7200),
        options=api.Options(virtual_wall_at_domain_edge=True),
        save=api.Save(folder="output/tumor-immune", full_data=api.FullData(interval=30, enabled=True)),
        substrates={
            "debris": api.Substrate(diffusion_coefficient=1),
            "oxygen": api.Substrate(
                initial_condition=38.0,
                diffusion_coefficient=100000.0,
                decay_rate=0.1,
                boundary=api.FixedBoundary(enabled=True, value=38.0),
            ),
            "ifn_gamma": api.Substrate(diffusion_coefficient=1000, decay_rate=0.1),
            "il_10": api.Substrate(diffusion_coefficient=1000, decay_rate=0.1),
        },
        cell_profiles={"immune": immune},
        cells={
            "tumor": api.Cell(
                custom_data={"sample": api.CustomDatum(value=1.0)},
                cycle=api.Cycle(model="live"),
                death=[
                    api.Death(
                        model="apoptosis",
                        parameters=death_volume_rates,
                        rate=5.31667e-05,
                    ),
                    api.Death(
                        model="necrosis",
                        parameters=death_volume_rates,
                        durations=[
                            api.PhaseDuration(fixed_duration=True),
                            api.PhaseDuration(fixed_duration=True, phase=1, duration=86400),
                        ],
                        rate=0.0028,
                    ),
                ],
                volume=api.CellVolume(
                    cytoplasmic_biomass_change_rate=0.0045,
                    nuclear_biomass_change_rate=0.0055,
                ),
                mechanics=api.Mechanics(cell_bm_repulsion_strength=10.0),
                motility=api.Motility(
                    speed=0,
                    persistence_time=5,
                    enabled=True,
                    chemotaxis=api.Chemotaxis(enabled=False, substrate="oxygen"),
                ),
                secretion={
                    "debris": api.Secretion(target=1),
                    "oxygen": api.Secretion(target=1, uptake=10),
                    "ifn_gamma": api.Secretion(target=1),
                    "il_10": api.Secretion(target=1),
                },
            ),
            "m0_macrophage": api.Cell(
                parent="tumor",
                profile="immune",
                cycle=api.Cycle(model="live", transitions=[api.PhaseTransition(rate=0)]),
                motility=api.Motility(
                    speed=1, migration_bias=0.25, chemotaxis=api.Chemotaxis(substrate="debris"),
                ),
                secretion={"debris": api.Secretion(uptake=1)},
                interactions=api.CellInteractions(
                    apoptotic_phagocytosis_rate=0.1,
                    necrotic_phagocytosis_rate=0.017,
                    other_dead_phagocytosis_rate=0.01,
                ),
            ),
            "m1_macrophage": api.Cell(
                parent="m0_macrophage",
                secretion={"ifn_gamma": api.Secretion(rate=10, uptake=1)},
                transformations={"m2_macrophage": 0.01},
            ),
            "m2_macrophage": api.Cell(
                parent="m0_macrophage",
                secretion={"ifn_gamma": api.Secretion(uptake=1), "il_10": api.Secretion(rate=10)},
            ),
            "naive_t_cell": api.Cell(
                parent="tumor",
                profile="immune",
                cycle=api.Cycle(model="live", transitions=[api.PhaseTransition(rate=7.2e-05)]),
                motility=api.Motility(
                    speed=1, migration_bias=0.5, chemotaxis=api.Chemotaxis(substrate="ifn_gamma"),
                ),
                secretion={"ifn_gamma": api.Secretion(uptake=1), "il_10": api.Secretion(uptake=1)},
                transformations={"cd8_t_cell": 0.001},
            ),
            "cd8_t_cell": api.Cell(
                parent="naive_t_cell",
                transformations={},
                interactions=api.CellInteractions(attack_duration=15, attack={"tumor": 0.1}),
            ),
            "exhausted_t_cell": api.Cell(
                parent="tumor",
                profile="immune",
                cycle=api.Cycle(model="live", transitions=[api.PhaseTransition(rate=0)]),
                motility=api.Motility(
                    speed=0.01,
                    migration_bias=0.1,
                    chemotaxis=api.Chemotaxis(substrate="ifn_gamma"),
                ),
                secretion={
                    "oxygen": api.Secretion(uptake=1.0),
                    "ifn_gamma": api.Secretion(uptake=1),
                    "il_10": api.Secretion(uptake=1),
                },
            ),
        },
        rules=[
            api.Ruleset(
                rows=[
                    api.Rule(
                        cell="tumor",
                        signal=api.Signal(kind="pressure"),
                        response="decreases",
                        behavior=api.Behavior(kind="cycle_entry"),
                        limit=0,
                        half_max=0.25,
                        hill=3,
                    ),
                    api.Rule(
                        cell="tumor",
                        signal=api.Signal(kind="substrate", substrate="oxygen"),
                        response="increases",
                        behavior=api.Behavior(kind="cycle_entry"),
                        limit=0.0072,
                        half_max=21.5,
                        hill=4,
                    ),
                    api.Rule(
                        cell="tumor",
                        signal=api.Signal(kind="substrate", substrate="oxygen"),
                        response="decreases",
                        behavior=api.Behavior(kind="necrosis"),
                        limit=0,
                        half_max=3.75,
                        hill=8,
                    ),
                    api.Rule(
                        cell="tumor",
                        signal=api.Signal(kind="damage"),
                        response="increases",
                        behavior=api.Behavior(kind="apoptosis"),
                        limit=0.023,
                        half_max=45,
                        hill=16,
                    ),
                    api.Rule(
                        cell="tumor",
                        signal=api.Signal(kind="dead"),
                        response="increases",
                        behavior=api.Behavior(kind="secretion", substrate="debris"),
                        limit=0.017,
                        half_max=0.1,
                        hill=10,
                        apply_to_dead=True,
                    ),
                    api.Rule(
                        cell="m0_macrophage",
                        signal=api.Signal(kind="contact_dead"),
                        response="decreases",
                        behavior=api.Behavior(kind="migration_speed"),
                        limit=0.1,
                        half_max=0.1,
                        hill=4,
                    ),
                    api.Rule(
                        cell="m0_macrophage",
                        signal=api.Signal(kind="contact_dead"),
                        response="increases",
                        behavior=api.Behavior(kind="transformation", cell="m1_macrophage"),
                        limit=0.05,
                        half_max=0.1,
                        hill=10,
                    ),
                    api.Rule(
                        cell="m0_macrophage",
                        signal=api.Signal(kind="dead"),
                        response="increases",
                        behavior=api.Behavior(kind="secretion", substrate="debris"),
                        limit=0.017,
                        half_max=0.1,
                        hill=10,
                        apply_to_dead=True,
                    ),
                    api.Rule(
                        cell="m1_macrophage",
                        signal=api.Signal(kind="contact_dead"),
                        response="decreases",
                        behavior=api.Behavior(kind="migration_speed"),
                        limit=0.1,
                        half_max=0.1,
                        hill=4,
                    ),
                    api.Rule(
                        cell="m1_macrophage",
                        signal=api.Signal(kind="substrate", substrate="oxygen"),
                        response="decreases",
                        behavior=api.Behavior(kind="transformation", cell="m2_macrophage"),
                        limit=0,
                        half_max=5,
                        hill=4,
                    ),
                    api.Rule(
                        cell="m1_macrophage",
                        signal=api.Signal(kind="dead"),
                        response="increases",
                        behavior=api.Behavior(kind="secretion", substrate="debris"),
                        limit=0.017,
                        half_max=0.1,
                        hill=10,
                        apply_to_dead=True,
                    ),
                    api.Rule(
                        cell="m2_macrophage",
                        signal=api.Signal(kind="contact_dead"),
                        response="decreases",
                        behavior=api.Behavior(kind="migration_speed"),
                        limit=0.1,
                        half_max=0.1,
                        hill=4,
                    ),
                    api.Rule(
                        cell="m2_macrophage",
                        signal=api.Signal(kind="dead"),
                        response="increases",
                        behavior=api.Behavior(kind="secretion", substrate="debris"),
                        limit=0.017,
                        half_max=0.1,
                        hill=10,
                        apply_to_dead=True,
                    ),
                    api.Rule(
                        cell="naive_t_cell",
                        signal=api.Signal(kind="substrate", substrate="il_10"),
                        response="decreases",
                        behavior=api.Behavior(kind="transformation", cell="cd8_t_cell"),
                        limit=0,
                        half_max=0.25,
                        hill=2,
                    ),
                    api.Rule(
                        cell="naive_t_cell",
                        signal=api.Signal(kind="substrate", substrate="ifn_gamma"),
                        response="increases",
                        behavior=api.Behavior(kind="transformation", cell="cd8_t_cell"),
                        limit=0.01,
                        half_max=0.25,
                        hill=2,
                    ),
                    api.Rule(
                        cell="naive_t_cell",
                        signal=api.Signal(kind="dead"),
                        response="increases",
                        behavior=api.Behavior(kind="secretion", substrate="debris"),
                        limit=0.017,
                        half_max=0.1,
                        hill=10,
                        apply_to_dead=True,
                    ),
                    api.Rule(
                        cell="cd8_t_cell",
                        signal=api.Signal(kind="substrate", substrate="il_10"),
                        response="decreases",
                        behavior=api.Behavior(kind="attack", cell="tumor"),
                        limit=0,
                        half_max=0.25,
                        hill=2,
                    ),
                    api.Rule(
                        cell="cd8_t_cell",
                        signal=api.Signal(kind="substrate", substrate="il_10"),
                        response="decreases",
                        behavior=api.Behavior(kind="migration_speed"),
                        limit=0.1,
                        half_max=0.25,
                        hill=2,
                    ),
                    api.Rule(
                        cell="cd8_t_cell",
                        signal=api.Signal(kind="contact", cell="tumor"),
                        response="decreases",
                        behavior=api.Behavior(kind="migration_speed"),
                        limit=0.1,
                        half_max=0.1,
                        hill=2,
                    ),
                    api.Rule(
                        cell="cd8_t_cell",
                        signal=api.Signal(kind="substrate", substrate="ifn_gamma"),
                        response="increases",
                        behavior=api.Behavior(kind="cycle_entry"),
                        limit=0.00041,
                        half_max=0.25,
                        hill=2,
                    ),
                    api.Rule(
                        cell="cd8_t_cell",
                        signal=api.Signal(kind="substrate", substrate="il_10"),
                        response="increases",
                        behavior=api.Behavior(kind="transformation", cell="exhausted_t_cell"),
                        limit=0.005,
                        half_max=0.25,
                        hill=4,
                    ),
                    api.Rule(
                        cell="cd8_t_cell",
                        signal=api.Signal(kind="dead"),
                        response="increases",
                        behavior=api.Behavior(kind="secretion", substrate="debris"),
                        limit=0.017,
                        half_max=0.1,
                        hill=10,
                        apply_to_dead=True,
                    ),
                    api.Rule(
                        cell="exhausted_t_cell",
                        signal=api.Signal(kind="dead"),
                        response="increases",
                        behavior=api.Behavior(kind="secretion", substrate="debris"),
                        limit=0.017,
                        half_max=0.1,
                        hill=10,
                        apply_to_dead=True,
                    ),
                ],
            ),
        ],
        initial=api.InitialPopulation(
            lattice=api.CellLattice(
                counts=[61, 61, 1],
                origin_um=[-540, -540, 0],
                spacing_um=[18, 18, 18],
                nearest_center=True,
                groups=[
                    api.LatticeGroup(cell_type="tumor", count=2000),
                    api.LatticeGroup(cell_type="m0_macrophage", count=400),
                    api.LatticeGroup(cell_type="naive_t_cell", count=400),
                ],
            ),
        ),
        insertions=[
            api.Insertion(
                time=1440,
                lattice=api.CellLattice(
                    cell_type="cd8_t_cell",
                    counts=[4, 25, 1],
                    origin_um=[-630, -216, 0],
                    spacing_um=[18, 18, 18],
                ),
            ),
            api.Insertion(
                time=2880,
                lattice=api.CellLattice(
                    cell_type="cd8_t_cell",
                    counts=[4, 25, 1],
                    origin_um=[576, -216, 0],
                    spacing_um=[18, 18, 18],
                ),
            ),
        ],
        native_names=api.NativeNames(
            cells={
                "m0_macrophage": "M0 macrophage",
                "m1_macrophage": "M1 macrophage",
                "m2_macrophage": "M2 macrophage",
                "naive_t_cell": "naive T cell",
                "cd8_t_cell": "CD8 T cell",
                "exhausted_t_cell": "exhausted T cell",
            },
            substrates={"ifn_gamma": "IFN-gamma", "il_10": "IL-10"},
        ),
    )
    return Model.from_object(config, input_root=Path(__file__).resolve().parent)


if __name__ == "__main__":
    result = build_model().simulate(output_dir="output/tumor-immune-python", snapshots=True)
    print(result.simulation_time, result.time_units, result.cell_count, "cells")
