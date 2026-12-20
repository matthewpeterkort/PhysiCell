"""Run six biology features together in an explicit numerical tissue fixture.

Cell labels and numeric coefficients are historical test inputs, not universal
or healthy defaults. See the feature roadmap and settings reference for controls.
"""



from pathlib import Path

from physicell import (
    BoundaryChange,
    CellType,
    ContactGuidance,
    Cycle,
    DeathModel,
    Domain,
    FiberMatrix,
    GrowthControl,
    HypoxiaResponse,
    InitialConditions,
    Mechanics,
    Metabolism,
    MichaelisMenten,
    MinimumSupply,
    Model,
    Motility,
    PerfusedVessels,
    PhaseTransition,
    Phenotype,
    PressureInhibition,
    Substrate,
    TimeSettings,
    VesselExchange,
)

INPUTS = Path(__file__).resolve().parent


def tissue() -> Model:
    cell = CellType(name="tumor", id=0, phenotype=Phenotype(
        cycle=Cycle(model="cycling_quiescent", transitions=[
            PhaseTransition(start_index=0, end_index=1, rate=100),
            PhaseTransition(start_index=1, end_index=0, rate=4, fixed_duration=True),
        ]),
        death=[DeathModel(model="apoptosis", rate=0), DeathModel(model="necrosis", rate=0)],
        motility=Motility(enabled=True, speed=0.5, persistence_time=0),
        mechanics=Mechanics(cell_cell_repulsion_strength=0, cell_cell_adhesion_strength=0),
        metabolism=Metabolism(uptake=[MichaelisMenten(substrate="glucose", max_rate=5.4, half_saturation=0.092)]),
        growth=GrowthControl(nutrient=MinimumSupply(substrate="glucose", half_response=0.1, source="uptake"),
                             crowding=PressureInhibition(half_response=1)),
        adaptation=HypoxiaResponse(oxygen="oxygen", threshold=0.05, induction_time=1, recovery_time=2),
        matrix_response=ContactGuidance(strength=1),
    ))
    return Model(
        domain=Domain(x_min=-60, x_max=60, y_min=-20, y_max=20, dx=40, dy=40, dz=40, use_2d=True),
        time=TimeSettings(duration=0.75, dt_diffusion=0.25, dt_phenotype=0.25, dt_mechanics=0.25),
        substrates=[Substrate(name="glucose", units="mM"), {
            "name": "oxygen", "units": "mM", "initial_condition": 0,
            "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0},
            "Dirichlet_options": [{"ID": "ymin", "enabled": True, "value": 0}],
        }],
        cell_types=[cell],
        initial_conditions=InitialConditions(positions="cells.csv"),
        matrix=FiberMatrix(geometry="fibers.csv"),
        vascular_supply=PerfusedVessels(geometry="vessels.csv", exchange=[
            VesselExchange(substrate="glucose", blood_concentration=1, permeability=5),
        ]),
        boundary_schedule=[BoundaryChange(time=0.5, substrate="oxygen", concentration=0.2)],
        track_lineage=True,
        input_root=INPUTS,
        seed=17,
        settings={"options": {"disable_automated_spring_adhesions": True}},
    )


if __name__ == "__main__":
    run = tissue().simulate(output_dir="output/tumor-biology/example", snapshots=True, cell_capacity=32)
    print("Glucose (mM)", run.final_snapshot.substrate("glucose"))
    print("Hypoxia memory", run.final_snapshot.cell_column("hypoxia_memory"))
    print("Lineage", run.final_snapshot.lineage)
