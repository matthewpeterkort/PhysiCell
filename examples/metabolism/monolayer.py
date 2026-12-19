"""Check the effective uptake curve at three glucose concentrations from Mao et al., Fig. 2B."""

from pathlib import Path

from physicell import Domain, InitialConditions, Metabolism, MichaelisMenten, Model, Substrate, TimeSettings

MODEL = Path(__file__).with_name("model.yaml")


def monolayer(initial_glucose: float, *, dt: float = 0.25) -> Model:
    """Represent one of 95,000 cells in 0.2 mL of medium, keeping the volume per cell fixed."""
    volume_per_cell = 0.2 * 1e12 / 95_000  # µm³
    width = 200
    depth = volume_per_cell / width**2
    tumor = Model.from_yaml(MODEL).get_cell_type("HCT116")
    tumor.configure(metabolism=Metabolism(uptake=[
        MichaelisMenten(substrate="glucose", max_rate=5.4, half_saturation=0.092),
    ]))
    return Model(
        domain=Domain(dx=width, dy=width, dz=depth, use_2d=True),
        time=TimeSettings(duration=240 - dt, dt_diffusion=dt, dt_mechanics=1, dt_phenotype=1),
        substrates=[Substrate(name="glucose", units="mM", initial_concentration=initial_glucose)],
        cell_types=[tumor],
        initial_conditions=InitialConditions(cells_per_type=1),
        seed=17,
    )


if __name__ == "__main__":
    directory = Path("output/metabolism/monolayer-check")
    results = []
    for initial in (0.10, 0.50, 1.32):
        result = monolayer(initial).simulate(output_dir=directory / f"{initial:.2f}", snapshots=True)
        results.append((initial, result.final_snapshot.substrate("glucose")[0]))
    print("Initial (mM)    4 hours (mM)")
    for initial, final in results:
        print(f"{initial:12.2f}    {final:12.5f}")
