"""Build the extended tumor–immune experiment directly from Python inputs."""

import physicell_api as api
from physicell import Model


def substrates():
    """Set diffusion, decay and boundary values for the four fields."""
    return {
        "debris": api.Substrate(
            units="dimensionless",
            initial_condition=0.0,
            diffusion_coefficient=1.0,
            decay_rate=0.0,
            boundary=api.FixedBoundary(enabled=False, value=0.0),
            faces={
                "xmin": api.BoundaryFace(enabled=False, value=0.0),
                "xmax": api.BoundaryFace(enabled=False, value=0.0),
                "ymin": api.BoundaryFace(enabled=False, value=0.0),
                "ymax": api.BoundaryFace(enabled=False, value=0.0),
                "zmin": api.BoundaryFace(enabled=False, value=0.0),
                "zmax": api.BoundaryFace(enabled=False, value=0.0),
            },
        ),
        "oxygen": api.Substrate(
            units="dimensionless",
            initial_condition=38.0,
            diffusion_coefficient=100000.0,
            decay_rate=0.1,
            boundary=api.FixedBoundary(enabled=True, value=38.0),
            faces={
                "xmin": api.BoundaryFace(enabled=True, value=38.0),
                "xmax": api.BoundaryFace(enabled=True, value=38.0),
                "ymin": api.BoundaryFace(enabled=True, value=38.0),
                "ymax": api.BoundaryFace(enabled=True, value=38.0),
                "zmin": api.BoundaryFace(enabled=True, value=20.0),
                "zmax": api.BoundaryFace(enabled=True, value=20.0),
            },
        ),
        "ifn_gamma": api.Substrate(
            units="dimensionless",
            initial_condition=0.0,
            diffusion_coefficient=1000.0,
            decay_rate=0.1,
            boundary=api.FixedBoundary(enabled=False, value=0.0),
            faces={
                "xmin": api.BoundaryFace(enabled=False, value=0.0),
                "xmax": api.BoundaryFace(enabled=False, value=0.0),
                "ymin": api.BoundaryFace(enabled=False, value=0.0),
                "ymax": api.BoundaryFace(enabled=False, value=0.0),
                "zmin": api.BoundaryFace(enabled=False, value=0.0),
                "zmax": api.BoundaryFace(enabled=False, value=0.0),
            },
        ),
        "il_10": api.Substrate(
            units="dimensionless",
            initial_condition=0.0,
            diffusion_coefficient=1000.0,
            decay_rate=0.1,
            boundary=api.FixedBoundary(enabled=False, value=0.0),
            faces={
                "xmin": api.BoundaryFace(enabled=False, value=0.0),
                "xmax": api.BoundaryFace(enabled=False, value=0.0),
                "ymin": api.BoundaryFace(enabled=False, value=0.0),
                "ymax": api.BoundaryFace(enabled=False, value=0.0),
                "zmin": api.BoundaryFace(enabled=False, value=0.0),
                "zmax": api.BoundaryFace(enabled=False, value=0.0),
            },
        ),
    }


def rules():
    """Keep the CBHG rows inline, including the final newline."""
    return api.Ruleset(
        version=3.0,
        protocol="CBHG",
        format="csv",
        csv_data="""\
tumor,pressure,decreases,cycle entry,0,0.25,3,0
tumor,oxygen,increases,cycle entry,0.0072,21.5,4,0
tumor,oxygen,decreases,necrosis,0,3.75,8,0
tumor,damage,increases,apoptosis,0.023,45,16,0
tumor,dead,increases,debris secretion,0.017,0.1,10,1
M0 macrophage,contact with dead cell,decreases,migration speed,0.1,0.1,4,0
M0 macrophage,contact with dead cell,increases,transform to M1 macrophage,0.05,0.1,10,0
M0 macrophage,dead,increases,debris secretion,0.017,0.1,10,1
M1 macrophage,contact with dead cell,decreases,migration speed,0.1,0.1,4,0
M1 macrophage,oxygen,decreases,transform to M2 macrophage,0,5,4,0
M1 macrophage,dead,increases,debris secretion,0.017,0.1,10,1
M2 macrophage,contact with dead cell,decreases,migration speed,0.1,0.1,4,0
M2 macrophage,dead,increases,debris secretion,0.017,0.1,10,1
naive T cell,IL-10,decreases,transform to CD8 T cell,0,0.25,2,0
naive T cell,IFN-gamma,increases,transform to CD8 T cell,0.01,0.25,2,0
naive T cell,dead,increases,debris secretion,0.017,0.1,10,1
CD8 T cell,IL-10,decreases,attack tumor,0,0.25,2,0
CD8 T cell,IL-10,decreases,migration speed,0.1,0.25,2,0
CD8 T cell,contact with tumor,decreases,migration speed,0.1,0.1,2,0
CD8 T cell,IFN-gamma,increases,cycle entry,0.00041,0.25,2,0
CD8 T cell,IL-10,increases,transform to exhausted T cell,0.005,0.25,4,0
CD8 T cell,dead,increases,debris secretion,0.017,0.1,10,1
exhausted T cell,dead,increases,debris secretion,0.017,0.1,10,1
""",
        enabled=True,
    )


def tumor():
    return api.Cell(
        id=0,
        volume=api.CellVolume(
            total=2494.0,
            nuclear=540.0,
            fluid_fraction=0.75,
            fluid_change_rate=0.05,
            cytoplasmic_biomass_change_rate=0.0045,
            nuclear_biomass_change_rate=0.0055,
            calcified_fraction=0.0,
            calcification_rate=0.0,
            relative_rupture_volume=2.0,
        ),
        cycle=api.Cycle(
            model="live",
            transitions=[
                api.PhaseTransition(rate=0.00072, start=0, end=0, fixed_duration=False)
            ],
            asymmetric_division=api.DivisionProbabilities(
                enabled=False,
                probabilities={
                    'tumor': 1.0,
                    'm0_macrophage': 0,
                    'm1_macrophage': 0,
                    'm2_macrophage': 0,
                    'naive_t_cell': 0,
                    'cd8_t_cell': 0,
                    'exhausted_t_cell': 0,
                },
            ),
        ),
        death=[
            api.Death(
                rate=5.31667e-05,
                model="apoptosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[api.PhaseDuration(duration=516.0, phase=0, fixed_duration=True)],
            ),
            api.Death(
                rate=0.0028,
                model="necrosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[
                    api.PhaseDuration(duration=0.0, phase=0, fixed_duration=True),
                    api.PhaseDuration(duration=86400.0, phase=1, fixed_duration=True),
                ],
            ),
        ],
        secretion={'debris': {'rate': 0.0, 'target': 1, 'uptake': 0.0, 'export_rate': 0.0}, 'oxygen': {'rate': 0, 'target': 1, 'uptake': 10, 'export_rate': 0}, 'ifn_gamma': {'rate': 0.0, 'target': 1, 'uptake': 0.0, 'export_rate': 0.0}, 'il_10': {'rate': 0.0, 'target': 1, 'uptake': 0.0, 'export_rate': 0.0}},
        motility=api.Motility(
            speed=0.0,
            persistence_time=5.0,
            migration_bias=0.0,
            enabled=True,
            planar=True,
            chemotaxis=api.Chemotaxis(direction=1, substrate="oxygen", enabled=False),
            advanced_chemotaxis=api.AdvancedChemotaxis(
                enabled=False,
                normalize_each_gradient=False,
                sensitivities={
                    'debris': 0.0,
                    'oxygen': 0.0,
                    'ifn_gamma': 0.0,
                    'il_10': 0.0,
                },
            ),
        ),
        mechanics=api.Mechanics(
            attachment_elastic_constant=0.01,
            attachment_rate=0.0,
            cell_bm_adhesion_strength=4.0,
            cell_bm_repulsion_strength=10.0,
            cell_cell_adhesion_strength=0.4,
            cell_cell_repulsion_strength=10.0,
            detachment_rate=0.0,
            relative_maximum_adhesion_distance=1.25,
            maximum_number_of_attachments=12,
            affinities={
                'tumor': 1,
                'm0_macrophage': 1.0,
                'm1_macrophage': 1.0,
                'm2_macrophage': 1.0,
                'naive_t_cell': 1.0,
                'cd8_t_cell': 1.0,
                'exhausted_t_cell': 1.0,
            },
            relative_equilibrium=api.EquilibriumDistance(enabled=False, value=1.8),
            absolute_equilibrium=api.EquilibriumDistance(enabled=False, value=15.12),
        ),
        interactions=api.CellInteractions(
            dead_phagocytosis_rate=0,
            apoptotic_phagocytosis_rate=0.0,
            necrotic_phagocytosis_rate=0.0,
            other_dead_phagocytosis_rate=0.0,
            attack_damage_rate=1.0,
            attack_duration=30.0,
            live_phagocytosis={'tumor': 0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            attack={'tumor': 0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            fusion={'tumor': 0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        ),
        transformations={'tumor': 0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        integrity=api.CellIntegrity(damage_rate=0.0, damage_repair_rate=0.0),
        custom_data={'sample': {'conserved': False, 'units': 'dimensionless', 'value': 1.0}},
    )


def m0_macrophage():
    return api.Cell(
        parent="tumor",
        id=1,
        volume=api.CellVolume(
            total=2494.0,
            nuclear=540.0,
            fluid_fraction=0.75,
            fluid_change_rate=0.05,
            cytoplasmic_biomass_change_rate=0.0045,
            nuclear_biomass_change_rate=0.0055,
            calcified_fraction=0.0,
            calcification_rate=0.0,
            relative_rupture_volume=2.0,
        ),
        cycle=api.Cycle(
            model="live",
            transitions=[
                api.PhaseTransition(rate=0.0, start=0, end=0, fixed_duration=False)
            ],
            asymmetric_division=api.DivisionProbabilities(
                enabled=False,
                probabilities={
                },
            ),
        ),
        death=[
            api.Death(
                rate=7.2e-05,
                model="apoptosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[api.PhaseDuration(duration=516.0, phase=0, fixed_duration=True)],
            ),
            api.Death(
                rate=0.0,
                model="necrosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[
                    api.PhaseDuration(duration=0.0, phase=0, fixed_duration=True),
                    api.PhaseDuration(duration=86400.0, phase=1, fixed_duration=True),
                ],
            ),
        ],
        secretion={'debris': {'rate': 0.0, 'target': 1, 'uptake': 1, 'export_rate': 0.0}, 'oxygen': {'rate': 0, 'target': 1, 'uptake': 10.0, 'export_rate': 0}, 'ifn_gamma': {'rate': 0, 'target': 1, 'uptake': 0.0, 'export_rate': 0.0}, 'il_10': {'rate': 0, 'target': 1, 'uptake': 0.0, 'export_rate': 0.0}},
        motility=api.Motility(
            speed=1.0,
            persistence_time=5.0,
            migration_bias=0.25,
            enabled=True,
            planar=True,
            chemotaxis=api.Chemotaxis(direction=1, substrate="debris", enabled=True),
            advanced_chemotaxis=api.AdvancedChemotaxis(
                enabled=False,
                normalize_each_gradient=False,
                sensitivities={
                    'debris': 0.0,
                    'oxygen': 0.0,
                    'ifn_gamma': 0.0,
                    'il_10': 0.0,
                },
            ),
        ),
        mechanics=api.Mechanics(
            attachment_elastic_constant=0.01,
            attachment_rate=0.0,
            cell_bm_adhesion_strength=4.0,
            cell_bm_repulsion_strength=10.0,
            cell_cell_adhesion_strength=0.0,
            cell_cell_repulsion_strength=10.0,
            detachment_rate=0.0,
            relative_maximum_adhesion_distance=1.25,
            maximum_number_of_attachments=12,
            affinities={
                'tumor': 1.0,
                'm0_macrophage': 1.0,
                'm1_macrophage': 1.0,
                'm2_macrophage': 1.0,
                'naive_t_cell': 1.0,
                'cd8_t_cell': 1.0,
                'exhausted_t_cell': 1.0,
            },
            relative_equilibrium=api.EquilibriumDistance(enabled=False, value=1.8),
            absolute_equilibrium=api.EquilibriumDistance(enabled=False, value=15.12),
        ),
        interactions=api.CellInteractions(
            dead_phagocytosis_rate=0,
            apoptotic_phagocytosis_rate=0.1,
            necrotic_phagocytosis_rate=0.017,
            other_dead_phagocytosis_rate=0.01,
            attack_damage_rate=1.0,
            attack_duration=30.0,
            live_phagocytosis={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            attack={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            fusion={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        ),
        transformations={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        integrity=api.CellIntegrity(damage_rate=0.0, damage_repair_rate=0.0),
        custom_data={'sample': {'conserved': False, 'units': 'dimensionless', 'value': 1.0}},
    )


def m1_macrophage():
    return api.Cell(
        parent="tumor",
        id=2,
        volume=api.CellVolume(
            total=2494.0,
            nuclear=540.0,
            fluid_fraction=0.75,
            fluid_change_rate=0.05,
            cytoplasmic_biomass_change_rate=0.0045,
            nuclear_biomass_change_rate=0.0055,
            calcified_fraction=0.0,
            calcification_rate=0.0,
            relative_rupture_volume=2.0,
        ),
        cycle=api.Cycle(
            model="live",
            transitions=[
                api.PhaseTransition(rate=0.0, start=0, end=0, fixed_duration=False)
            ],
            asymmetric_division=api.DivisionProbabilities(
                enabled=False,
                probabilities={
                },
            ),
        ),
        death=[
            api.Death(
                rate=7.2e-05,
                model="apoptosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[api.PhaseDuration(duration=516.0, phase=0, fixed_duration=True)],
            ),
            api.Death(
                rate=0.0,
                model="necrosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[
                    api.PhaseDuration(duration=0.0, phase=0, fixed_duration=True),
                    api.PhaseDuration(duration=86400.0, phase=1, fixed_duration=True),
                ],
            ),
        ],
        secretion={'debris': {'rate': 0.0, 'target': 1, 'uptake': 1, 'export_rate': 0.0}, 'oxygen': {'rate': 0, 'target': 1, 'uptake': 10.0, 'export_rate': 0}, 'ifn_gamma': {'rate': 10, 'target': 1, 'uptake': 1.0, 'export_rate': 0.0}, 'il_10': {'rate': 0, 'target': 1, 'uptake': 0.0, 'export_rate': 0.0}},
        motility=api.Motility(
            speed=1.0,
            persistence_time=5.0,
            migration_bias=0.25,
            enabled=True,
            planar=True,
            chemotaxis=api.Chemotaxis(direction=1, substrate="debris", enabled=True),
            advanced_chemotaxis=api.AdvancedChemotaxis(
                enabled=False,
                normalize_each_gradient=False,
                sensitivities={
                    'debris': 0.0,
                    'oxygen': 0.0,
                    'ifn_gamma': 0.0,
                    'il_10': 0.0,
                },
            ),
        ),
        mechanics=api.Mechanics(
            attachment_elastic_constant=0.01,
            attachment_rate=0.0,
            cell_bm_adhesion_strength=4.0,
            cell_bm_repulsion_strength=10.0,
            cell_cell_adhesion_strength=0.0,
            cell_cell_repulsion_strength=10.0,
            detachment_rate=0.0,
            relative_maximum_adhesion_distance=1.25,
            maximum_number_of_attachments=12,
            affinities={
                'tumor': 1.0,
                'm0_macrophage': 1.0,
                'm1_macrophage': 1.0,
                'm2_macrophage': 1.0,
                'naive_t_cell': 1.0,
                'cd8_t_cell': 1.0,
                'exhausted_t_cell': 1.0,
            },
            relative_equilibrium=api.EquilibriumDistance(enabled=False, value=1.8),
            absolute_equilibrium=api.EquilibriumDistance(enabled=False, value=15.12),
        ),
        interactions=api.CellInteractions(
            dead_phagocytosis_rate=0,
            apoptotic_phagocytosis_rate=0.1,
            necrotic_phagocytosis_rate=0.017,
            other_dead_phagocytosis_rate=0.01,
            attack_damage_rate=1.0,
            attack_duration=30.0,
            live_phagocytosis={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            attack={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            fusion={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        ),
        transformations={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.01, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        integrity=api.CellIntegrity(damage_rate=0.0, damage_repair_rate=0.0),
        custom_data={'sample': {'conserved': False, 'units': 'dimensionless', 'value': 1.0}},
    )


def m2_macrophage():
    return api.Cell(
        parent="tumor",
        id=3,
        volume=api.CellVolume(
            total=2494.0,
            nuclear=540.0,
            fluid_fraction=0.75,
            fluid_change_rate=0.05,
            cytoplasmic_biomass_change_rate=0.0045,
            nuclear_biomass_change_rate=0.0055,
            calcified_fraction=0.0,
            calcification_rate=0.0,
            relative_rupture_volume=2.0,
        ),
        cycle=api.Cycle(
            model="live",
            transitions=[
                api.PhaseTransition(rate=0.0, start=0, end=0, fixed_duration=False)
            ],
            asymmetric_division=api.DivisionProbabilities(
                enabled=False,
                probabilities={
                },
            ),
        ),
        death=[
            api.Death(
                rate=7.2e-05,
                model="apoptosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[api.PhaseDuration(duration=516.0, phase=0, fixed_duration=True)],
            ),
            api.Death(
                rate=0.0,
                model="necrosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[
                    api.PhaseDuration(duration=0.0, phase=0, fixed_duration=True),
                    api.PhaseDuration(duration=86400.0, phase=1, fixed_duration=True),
                ],
            ),
        ],
        secretion={'debris': {'rate': 0.0, 'target': 1, 'uptake': 1, 'export_rate': 0.0}, 'oxygen': {'rate': 0, 'target': 1, 'uptake': 10.0, 'export_rate': 0}, 'ifn_gamma': {'rate': 0, 'target': 1, 'uptake': 1.0, 'export_rate': 0.0}, 'il_10': {'rate': 10, 'target': 1, 'uptake': 0.0, 'export_rate': 0.0}},
        motility=api.Motility(
            speed=1.0,
            persistence_time=5.0,
            migration_bias=0.25,
            enabled=True,
            planar=True,
            chemotaxis=api.Chemotaxis(direction=1, substrate="debris", enabled=True),
            advanced_chemotaxis=api.AdvancedChemotaxis(
                enabled=False,
                normalize_each_gradient=False,
                sensitivities={
                    'debris': 0.0,
                    'oxygen': 0.0,
                    'ifn_gamma': 0.0,
                    'il_10': 0.0,
                },
            ),
        ),
        mechanics=api.Mechanics(
            attachment_elastic_constant=0.01,
            attachment_rate=0.0,
            cell_bm_adhesion_strength=4.0,
            cell_bm_repulsion_strength=10.0,
            cell_cell_adhesion_strength=0.0,
            cell_cell_repulsion_strength=10.0,
            detachment_rate=0.0,
            relative_maximum_adhesion_distance=1.25,
            maximum_number_of_attachments=12,
            affinities={
                'tumor': 1.0,
                'm0_macrophage': 1.0,
                'm1_macrophage': 1.0,
                'm2_macrophage': 1.0,
                'naive_t_cell': 1.0,
                'cd8_t_cell': 1.0,
                'exhausted_t_cell': 1.0,
            },
            relative_equilibrium=api.EquilibriumDistance(enabled=False, value=1.8),
            absolute_equilibrium=api.EquilibriumDistance(enabled=False, value=15.12),
        ),
        interactions=api.CellInteractions(
            dead_phagocytosis_rate=0,
            apoptotic_phagocytosis_rate=0.1,
            necrotic_phagocytosis_rate=0.017,
            other_dead_phagocytosis_rate=0.01,
            attack_damage_rate=1.0,
            attack_duration=30.0,
            live_phagocytosis={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            attack={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            fusion={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        ),
        transformations={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        integrity=api.CellIntegrity(damage_rate=0.0, damage_repair_rate=0.0),
        custom_data={'sample': {'conserved': False, 'units': 'dimensionless', 'value': 1.0}},
    )


def naive_t_cell():
    return api.Cell(
        parent="tumor",
        id=4,
        volume=api.CellVolume(
            total=2494.0,
            nuclear=540.0,
            fluid_fraction=0.75,
            fluid_change_rate=0.05,
            cytoplasmic_biomass_change_rate=0.0045,
            nuclear_biomass_change_rate=0.0055,
            calcified_fraction=0.0,
            calcification_rate=0.0,
            relative_rupture_volume=2.0,
        ),
        cycle=api.Cycle(
            model="live",
            transitions=[
                api.PhaseTransition(rate=7.2e-05, start=0, end=0, fixed_duration=False)
            ],
            asymmetric_division=api.DivisionProbabilities(
                enabled=False,
                probabilities={
                },
            ),
        ),
        death=[
            api.Death(
                rate=7.2e-05,
                model="apoptosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[api.PhaseDuration(duration=516.0, phase=0, fixed_duration=True)],
            ),
            api.Death(
                rate=0.0,
                model="necrosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[
                    api.PhaseDuration(duration=0.0, phase=0, fixed_duration=True),
                    api.PhaseDuration(duration=86400.0, phase=1, fixed_duration=True),
                ],
            ),
        ],
        secretion={'debris': {'rate': 0.0, 'target': 1, 'uptake': 0, 'export_rate': 0.0}, 'oxygen': {'rate': 0, 'target': 1, 'uptake': 10.0, 'export_rate': 0}, 'ifn_gamma': {'rate': 0, 'target': 1, 'uptake': 1, 'export_rate': 0.0}, 'il_10': {'rate': 0, 'target': 1, 'uptake': 1, 'export_rate': 0.0}},
        motility=api.Motility(
            speed=1.0,
            persistence_time=5.0,
            migration_bias=0.5,
            enabled=True,
            planar=True,
            chemotaxis=api.Chemotaxis(direction=1, substrate="ifn_gamma", enabled=True),
            advanced_chemotaxis=api.AdvancedChemotaxis(
                enabled=False,
                normalize_each_gradient=False,
                sensitivities={
                    'debris': 0.0,
                    'oxygen': 0.0,
                    'ifn_gamma': 0.0,
                    'il_10': 0.0,
                },
            ),
        ),
        mechanics=api.Mechanics(
            attachment_elastic_constant=0.01,
            attachment_rate=0.0,
            cell_bm_adhesion_strength=4.0,
            cell_bm_repulsion_strength=10.0,
            cell_cell_adhesion_strength=0.0,
            cell_cell_repulsion_strength=10.0,
            detachment_rate=0.0,
            relative_maximum_adhesion_distance=1.25,
            maximum_number_of_attachments=12,
            affinities={
                'tumor': 1.0,
                'm0_macrophage': 1.0,
                'm1_macrophage': 1.0,
                'm2_macrophage': 1.0,
                'naive_t_cell': 1.0,
                'cd8_t_cell': 1.0,
                'exhausted_t_cell': 1.0,
            },
            relative_equilibrium=api.EquilibriumDistance(enabled=False, value=1.8),
            absolute_equilibrium=api.EquilibriumDistance(enabled=False, value=15.12),
        ),
        interactions=api.CellInteractions(
            dead_phagocytosis_rate=0,
            apoptotic_phagocytosis_rate=0.0,
            necrotic_phagocytosis_rate=0.0,
            other_dead_phagocytosis_rate=0.0,
            attack_damage_rate=1.0,
            attack_duration=30.0,
            live_phagocytosis={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            attack={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            fusion={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        ),
        transformations={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.001, 'exhausted_t_cell': 0.0},
        integrity=api.CellIntegrity(damage_rate=0.0, damage_repair_rate=0.0),
        custom_data={'sample': {'conserved': False, 'units': 'dimensionless', 'value': 1.0}},
    )


def cd8_t_cell():
    return api.Cell(
        parent="tumor",
        id=5,
        volume=api.CellVolume(
            total=2494.0,
            nuclear=540.0,
            fluid_fraction=0.75,
            fluid_change_rate=0.05,
            cytoplasmic_biomass_change_rate=0.0045,
            nuclear_biomass_change_rate=0.0055,
            calcified_fraction=0.0,
            calcification_rate=0.0,
            relative_rupture_volume=2.0,
        ),
        cycle=api.Cycle(
            model="live",
            transitions=[
                api.PhaseTransition(rate=7.2e-05, start=0, end=0, fixed_duration=False)
            ],
            asymmetric_division=api.DivisionProbabilities(
                enabled=False,
                probabilities={
                },
            ),
        ),
        death=[
            api.Death(
                rate=7.2e-05,
                model="apoptosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[api.PhaseDuration(duration=516.0, phase=0, fixed_duration=True)],
            ),
            api.Death(
                rate=0.0,
                model="necrosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[
                    api.PhaseDuration(duration=0.0, phase=0, fixed_duration=True),
                    api.PhaseDuration(duration=86400.0, phase=1, fixed_duration=True),
                ],
            ),
        ],
        secretion={'debris': {'rate': 0.0, 'target': 1, 'uptake': 0, 'export_rate': 0.0}, 'oxygen': {'rate': 0, 'target': 1, 'uptake': 10.0, 'export_rate': 0}, 'ifn_gamma': {'rate': 0, 'target': 1, 'uptake': 1, 'export_rate': 0.0}, 'il_10': {'rate': 0, 'target': 1, 'uptake': 1, 'export_rate': 0.0}},
        motility=api.Motility(
            speed=1.0,
            persistence_time=5.0,
            migration_bias=0.5,
            enabled=True,
            planar=True,
            chemotaxis=api.Chemotaxis(direction=1, substrate="ifn_gamma", enabled=True),
            advanced_chemotaxis=api.AdvancedChemotaxis(
                enabled=False,
                normalize_each_gradient=False,
                sensitivities={
                    'debris': 0.0,
                    'oxygen': 0.0,
                    'ifn_gamma': 0.0,
                    'il_10': 0.0,
                },
            ),
        ),
        mechanics=api.Mechanics(
            attachment_elastic_constant=0.01,
            attachment_rate=0.0,
            cell_bm_adhesion_strength=4.0,
            cell_bm_repulsion_strength=10.0,
            cell_cell_adhesion_strength=0.0,
            cell_cell_repulsion_strength=10.0,
            detachment_rate=0.0,
            relative_maximum_adhesion_distance=1.25,
            maximum_number_of_attachments=12,
            affinities={
                'tumor': 1.0,
                'm0_macrophage': 1.0,
                'm1_macrophage': 1.0,
                'm2_macrophage': 1.0,
                'naive_t_cell': 1.0,
                'cd8_t_cell': 1.0,
                'exhausted_t_cell': 1.0,
            },
            relative_equilibrium=api.EquilibriumDistance(enabled=False, value=1.8),
            absolute_equilibrium=api.EquilibriumDistance(enabled=False, value=15.12),
        ),
        interactions=api.CellInteractions(
            dead_phagocytosis_rate=0,
            apoptotic_phagocytosis_rate=0.0,
            necrotic_phagocytosis_rate=0.0,
            other_dead_phagocytosis_rate=0.0,
            attack_damage_rate=1.0,
            attack_duration=15.0,
            live_phagocytosis={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            attack={'tumor': 0.1, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            fusion={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        ),
        transformations={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        integrity=api.CellIntegrity(damage_rate=0.0, damage_repair_rate=0.0),
        custom_data={'sample': {'conserved': False, 'units': 'dimensionless', 'value': 1.0}},
    )


def exhausted_t_cell():
    return api.Cell(
        parent="tumor",
        id=6,
        volume=api.CellVolume(
            total=2494.0,
            nuclear=540.0,
            fluid_fraction=0.75,
            fluid_change_rate=0.05,
            cytoplasmic_biomass_change_rate=0.0045,
            nuclear_biomass_change_rate=0.0055,
            calcified_fraction=0.0,
            calcification_rate=0.0,
            relative_rupture_volume=2.0,
        ),
        cycle=api.Cycle(
            model="live",
            transitions=[
                api.PhaseTransition(rate=0.0, start=0, end=0, fixed_duration=False)
            ],
            asymmetric_division=api.DivisionProbabilities(
                enabled=False,
                probabilities={
                },
            ),
        ),
        death=[
            api.Death(
                rate=7.2e-05,
                model="apoptosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[api.PhaseDuration(duration=516.0, phase=0, fixed_duration=True)],
            ),
            api.Death(
                rate=0.0,
                model="necrosis",
                parameters=api.DeathParameters(
                    unlysed_fluid_change_rate=0.05,
                    lysed_fluid_change_rate=0.0,
                    cytoplasmic_biomass_change_rate=0.0166667,
                    nuclear_biomass_change_rate=0.00583333,
                    calcification_rate=0.0,
                    relative_rupture_volume=2.0,
                ),
                durations=[
                    api.PhaseDuration(duration=0.0, phase=0, fixed_duration=True),
                    api.PhaseDuration(duration=86400.0, phase=1, fixed_duration=True),
                ],
            ),
        ],
        secretion={'debris': {'rate': 0.0, 'target': 1, 'uptake': 0, 'export_rate': 0.0}, 'oxygen': {'rate': 0, 'target': 1, 'uptake': 1.0, 'export_rate': 0}, 'ifn_gamma': {'rate': 0, 'target': 1, 'uptake': 1, 'export_rate': 0.0}, 'il_10': {'rate': 0, 'target': 1, 'uptake': 1, 'export_rate': 0.0}},
        motility=api.Motility(
            speed=0.01,
            persistence_time=5.0,
            migration_bias=0.1,
            enabled=True,
            planar=True,
            chemotaxis=api.Chemotaxis(direction=1, substrate="ifn_gamma", enabled=True),
            advanced_chemotaxis=api.AdvancedChemotaxis(
                enabled=False,
                normalize_each_gradient=False,
                sensitivities={
                    'debris': 0.0,
                    'oxygen': 0.0,
                    'ifn_gamma': 0.0,
                    'il_10': 0.0,
                },
            ),
        ),
        mechanics=api.Mechanics(
            attachment_elastic_constant=0.01,
            attachment_rate=0.0,
            cell_cell_adhesion_strength=0.0,
            cell_cell_repulsion_strength=10.0,
            detachment_rate=0.0,
            relative_maximum_adhesion_distance=1.25,
            maximum_number_of_attachments=12,
            affinities={
                'tumor': 1.0,
                'm0_macrophage': 1.0,
                'm1_macrophage': 1.0,
                'm2_macrophage': 1.0,
                'naive_t_cell': 1.0,
                'cd8_t_cell': 1.0,
                'exhausted_t_cell': 1.0,
            },
            relative_equilibrium=api.EquilibriumDistance(enabled=False, value=1.8),
            absolute_equilibrium=api.EquilibriumDistance(enabled=False, value=15.12),
        ),
        interactions=api.CellInteractions(
            dead_phagocytosis_rate=0,
            apoptotic_phagocytosis_rate=0.0,
            necrotic_phagocytosis_rate=0.0,
            other_dead_phagocytosis_rate=0.0,
            attack_damage_rate=1.0,
            attack_duration=30.0,
            live_phagocytosis={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            attack={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
            fusion={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        ),
        transformations={'tumor': 0.0, 'm0_macrophage': 0.0, 'm1_macrophage': 0.0, 'm2_macrophage': 0.0, 'naive_t_cell': 0.0, 'cd8_t_cell': 0.0, 'exhausted_t_cell': 0.0},
        integrity=api.CellIntegrity(damage_rate=0.0, damage_repair_rate=0.0),
        custom_data={'sample': {'conserved': False, 'units': 'dimensionless', 'value': 1.0}},
    )


def initial_tissue():
    """Fill sites from the center outward in group order."""
    return api.InitialPopulation(
        random_per_type=0,
        enabled=True,
        lattice=api.CellLattice(
            counts=[61, 61, 1],
            origin_um=[-540.0, -540.0, 0.0],
            spacing_um=[18.0, 18.0, 18.0],
            groups=[
                api.LatticeGroup(cell_type="tumor", count=2000),
                api.LatticeGroup(cell_type="m0_macrophage", count=400),
                api.LatticeGroup(cell_type="naive_t_cell", count=400),
            ],
            nearest_center=True,
        ),
    )


def insertions():
    """Introduce CD8 T cells from opposite sides after one and two days."""
    return [
        api.Insertion(
            time=1440.0,
            lattice=api.CellLattice(
                counts=[4, 25, 1],
                origin_um=[-630.0, -216.0, 0.0],
                spacing_um=[18.0, 18.0, 18.0],
                cell_type="cd8_t_cell",
            ),
        ),
        api.Insertion(
            time=2880.0,
            lattice=api.CellLattice(
                counts=[4, 25, 1],
                origin_um=[576.0, -216.0, 0.0],
                spacing_um=[18.0, 18.0, 18.0],
                cell_type="cd8_t_cell",
            ),
        ),
    ]


def build_model() -> Model:
    config = api.Model(
        domain=api.Domain(x=[-750, 750], y=[-750, 750], spacing=20, thickness=20),
        overall=api.Overall(
            max_time=7200.0,
            dt_diffusion=0.01,
            dt_mechanics=0.1,
            dt_phenotype=6.0,
            time_units="min",
            space_units="micron",
        ),
        save=api.Save(folder="output/tumor-immune", full_data=api.FullData(enabled=True, interval=30.0)),
        options=api.Options(
            virtual_wall_at_domain_edge=True, seed=0
        ),
        native_names={'cells': {'m0_macrophage': 'M0 macrophage', 'm1_macrophage': 'M1 macrophage', 'm2_macrophage': 'M2 macrophage', 'naive_t_cell': 'naive T cell', 'cd8_t_cell': 'CD8 T cell', 'exhausted_t_cell': 'exhausted T cell'}, 'substrates': {'ifn_gamma': 'IFN-gamma', 'il_10': 'IL-10'}},
        substrates=substrates(),
        field_options=api.FieldOptions(track_internalized_substrates=False),
        cells={
            'tumor': tumor(),
            'm0_macrophage': m0_macrophage(),
            'm1_macrophage': m1_macrophage(),
            'm2_macrophage': m2_macrophage(),
            'naive_t_cell': naive_t_cell(),
            'cd8_t_cell': cd8_t_cell(),
            'exhausted_t_cell': exhausted_t_cell(),
        },
        rules=[rules()],
        initial=initial_tissue(),
        insertions=insertions(),
    )
    return Model.from_object(config)


if __name__ == "__main__":
    model = build_model()
    result = model.simulate(output_dir="output/tumor-immune-python", snapshots=True)
    print(result.simulation_time, result.time_units, result.cell_count, "cells")
