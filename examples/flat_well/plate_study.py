"""Compare no handling, returning a sample, fresh medium and losses from rinsing the same plate."""

from dataclasses import replace
from pathlib import Path

from physicell import LiquidEvent, PlateSurface, PlateWash
from physicell.experiments.arguments import study_parser
from physicell.study import Exchange, WellStudy
from physicell.study_profiles import fingerprint, read_input
from physicell.well_observations import read_rows, write_rows

HERE = Path(__file__).parent


def studies(config):
    settings = read_input(config)
    if settings["schema_version"] != 1:
        raise ValueError("Expected plate control schema 1")
    study = WellStudy.from_yaml(HERE / settings["study"]).with_profile(HERE / settings["profile"])
    if "spreading" in settings:
        study = study.with_profile(HERE / settings["spreading"])
    surface = PlateSurface.read(settings["plate_surface"]) if "plate_surface" in settings else None
    protocol = replace(study.protocol, positions=settings["positions"], plate_surface=surface)
    event, = protocol.exchanges
    observation = replace(study.observation, cell_readouts=(*study.observation.cell_readouts, *settings["cell_readouts"]))
    reference = replace(study, protocol=protocol, observation=observation,
                        files={**study.files, str(config.resolve()): fingerprint(config)})
    wash = PlateWash(time=event.time_min, **settings["wash"])
    returned = Exchange(time_min=event.time_min, fraction=event.fraction, action="return")
    vehicle = replace(reference, observation=replace(observation, holdouts=()),
                      protocol=replace(protocol, wells=tuple(w for w in protocol.wells if w.name == w.control)))
    yield "untouched", replace(vehicle, protocol=replace(vehicle.protocol, exchanges=()))
    yield "returned", replace(vehicle, protocol=replace(vehicle.protocol, exchanges=(returned,)))
    yield "fresh", reference
    yield "wash", replace(reference, protocol=replace(protocol, plate_washes=(wash,)))
    if "liquid_events" in settings:
        fill = replace(protocol, liquid_events=tuple(LiquidEvent.read(e) for e in settings["liquid_events"]))
        yield "fill", replace(reference, protocol=fill)
        yield "fill-wash", replace(reference, protocol=replace(fill, plate_washes=(wash,)))


def run(output, config, **options):
    results = []
    output.mkdir(parents=True)
    for name, study in studies(config):
        study.run(output / name, diagnostic=True, **options)
        time = study.protocol.treatment_min
        for case in study.resolve():
            location = output / name / case.key
            counts = list(read_rows(location / "reconciliation.csv"))
            before = next(r for r in counts if float(r["time_min"]) == time)
            losses = [r for r in read_rows(location / "wash_census.csv") if r["viability"] == "live"] if study.protocol.plate_washes else []
            discarded = sum(int(row["discarded"]) for row in losses)
            cargo = [row for row in read_rows(location / "bath.csv") if float(row["time_min"]) == study.protocol.end_min]
            for row in cargo:
                total = float(row["initial_fmol"]) + float(row["added_fmol"]) + float(row["inserted_fmol"])
                if abs(float(row["residual_fmol"])) > 1e-12 + total * 1e-5:
                    raise ValueError(f"Unreconciled {location} {row['substrate']}")
            result = dict(arm=name, path=case.key, live_before=int(before["live"]), discarded=discarded,
                          live_after=int(before["live"]) - discarded, final_live=int(counts[-1]["live"]),
                          divisions=int(counts[-1]["division"]), deaths=int(counts[-1]["death_onset"]))
            result.update({r["substrate"] + "_washed_fmol": float(r.get("washed_fmol", 0)) for r in cargo})
            results.append(result)
    write_rows(output / "summary.csv", results)


if __name__ == "__main__":
    run(**vars(study_parser(__doc__, config=HERE / "profiles/components/plate-controls.yaml", capacity=64).parse_args()))
