"""Cross founder abundance with sister partition using a single frozen plate."""

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import replace
from itertools import groupby, product
from pathlib import Path

from physicell.founders import FounderPlan
from physicell.study_profiles import Profile, fingerprint, read_input
from physicell.well_observations import read_rows, write_rows

if __package__:
    from .au565_sister_analysis import outcome_counts, read_simulation
    from .multigeneration import compare_lifetimes, cycle_study, generations
else:
    from au565_sister_analysis import outcome_counts, read_simulation
    from multigeneration import compare_lifetimes, cycle_study, generations

RECIPE = Path(__file__).with_suffix(".yaml")


def _fields(spec):
    if "fields" in spec:
        if set(spec) & {"pool", "mean_fmol", "cv", "shares"} or not spec["fields"]:
            raise ValueError("Use either grouped fields or one founder pool")
        return spec["fields"]
    return {spec["pool"]: {k: spec[k] for k in ("mean_fmol", "cv")}}


def _partitions(spec, asymmetric):
    if "fields" in spec:
        groups = spec["partitions"]
    else:
        pool = spec["pool"]
        groups = {pool + "_split": [{pool: value} for value in spec["shares"]]}
    assigned = set()
    for name, rows in groups.items():
        pools = list(rows[0]) if rows else []
        if (not pools or assigned.intersection(pools) or not set(pools) <= _fields(spec).keys()
                or any(row.keys() != rows[0].keys() for row in rows)):
            raise ValueError(f"Invalid partition group {name}")
        assigned.update(pools)
        yield dict(name=name, mode="empirical", orientation="random_sister", pools=pools,
                   shares=rows if asymmetric else [dict.fromkeys(pools, 0.5)])


def opening_reserve(study, cell_type, plate, output, minutes):
    """Give S founders an explicit free inventory for their initially active forks."""
    if not math.isfinite(minutes) or minutes < 0:
        raise ValueError("Opening reserve must be finite and nonnegative")
    cases = study.resolve()
    model = next(cases).model
    replication = model.get_cell_type(cell_type).phenotype.intracellular_chemistry.replication
    forks = replication.forks
    if not forks or not forks.initial_fired_origins:
        raise ValueError("A reserve requires initially fired origins")
    bases = {replication.nucleotide: forks.nucleotides_per_bp, **(forks.additional_nucleotides_per_bp or {})}
    species = model.get_cell_type(cell_type).phenotype.intracellular_chemistry.species
    initial = {s.name: s.initial_fmol or 0 for s in species if s.name in bases}
    with Path(plate).open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        columns = list(reader.fieldnames or ())
    for base in bases:
        column = "pool_fmol." + base
        if column in columns:
            raise ValueError(f"Reserve would overwrite measured {column}")
        columns.append(column)
    for row in rows:
        if row["type"] != cell_type:
            raise ValueError("Opening reserve requires a single cell type")
        copying = int(row["phase_index"]) == replication.phase
        remaining = forks.template_bp * (1 - float(row.get("replication_fraction", 0)))
        length = min(remaining, 2 * forks.initial_fired_origins * forks.speed_bp_per_min * minutes) if copying else 0
        for base, coefficient in bases.items():
            row["pool_fmol." + base] = initial[base] + length * coefficient / 602214076
    output.mkdir(parents=True, exist_ok=True)
    dest = output.resolve() / "opening-reserve.csv"
    with dest.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    evidence = replace(study.protocol.evidence, status="synthetic",
                       method=f"Add {minutes:g} min of initial S-fork demand as free dNTPs, capped at remaining DNA")
    return replace(study, protocol=replace(study.protocol, positions=str(dest), evidence=evidence),
                   files={**study.files, str(dest): fingerprint(dest)})


def comparison(source, plate, output, challenge, *, config=RECIPE, seeds=None, control=None,
               reserve_min=None, wells=None, add_profiles=(), readouts=()):
    """Use one materialized plate per abundance arm, shared across doses and partition rules."""
    config = Path(config).resolve()
    recipe = read_input(config)
    spec = recipe["challenges"][challenge]
    cell, fields = recipe["cell_type"], _fields(spec)
    cycle = config.parent / recipe["cycle_recipe"]
    study = cycle_study(source, cycle, spec["arm"], plate, frozen=plate, wells=wells)
    row = spec["controls"][control] if control is not None else {}
    omit = set(row.get("omit_profiles", ()))
    if omit - set(spec.get("profiles", ())):
        raise ValueError("Cannot omit an undeclared profile")
    if control is not None and not any(row.get(k) for k in ("settings", "omit_profiles", "add_profiles", "condition_values", "reporter_threshold")):
        raise ValueError("A control must change at least one input")
    for component in (*spec.get("profiles", ()), *row.get("add_profiles", ())):
        if component not in omit:
            study = study.with_profile(cycle.parent / "profiles" / "components" / (component + ".yaml"))
    if "omit_condition" in row:
        parameters = dict(study.condition.parameters)
        for name in row["omit_condition"]:
            if name not in parameters or parameters[name].evidence.status != "synthetic":
                raise ValueError(f"Only a replaced synthetic condition may be omitted: {name}")
            del parameters[name]
        study = replace(study, condition=replace(study.condition, parameters=parameters))
    if "condition_values" in row:
        evidence = replace(study.protocol.evidence, status="synthetic", source=str(config),
                           method=f"From-plating intervention {control}")
        params = {name: replace(study.condition.parameters[name], values=(value,), evidence=evidence)
                  for name, value in row["condition_values"].items()}
        overlay = Profile(name=control, revision="1", parameters=params, evidence=evidence, settings={},
                          replaces=tuple("parameters/" + key for key in params))
        study = replace(study, additional_profiles=(*study.additional_profiles, overlay))
    if "settings" in row:
        section = row.get("section", "intracellular_chemistry")
        if section not in {"intracellular_chemistry", "protein_synthesis", "metabolism"}:
            raise ValueError("Select a chemistry, metabolism or protein synthesis intervention")
        base = f"/cell_definitions/{cell}/phenotype/{section}/"
        overlay = Profile(name=control, revision="1", parameters={},
                          evidence=replace(study.protocol.evidence, status="synthetic", source=str(config),
                                           method=f"From-plating intervention {control}"),
                          replaces=tuple(base + path for path in row["replace"]),
                          settings={"cell_definitions": [{"name": cell, "phenotype": {
                              section: row["settings"]}}]})
        study = replace(study, additional_profiles=(*study.additional_profiles, overlay))
    for path in add_profiles:
        study = study.with_profile(path)
    if reserve_min is not None:
        study = opening_reserve(study, cell, plate, output, reserve_min)
    if "mesh_xy" in spec:
        study = replace(study, protocol=replace(study.protocol, mesh_xy=tuple(spec["mesh_xy"])))
    columns = tuple("chemical_pool_" + key for key in (*fields, *spec["readouts"]))
    columns += tuple(spec.get("observables", ())) + tuple(row.get("observables", ())) + tuple(readouts)
    if "production_profile" in spec:
        study = study.with_profile(cycle.parent / "profiles" / "components" / (spec["production_profile"] + ".yaml"))
        columns += ("translation_active_time_cyclin_D_CDK46_min", "translation_requested_cyclin_D_CDK46_fmol",
                    "expression_capacity_cyclin_D_CDK46", "chemical_extent_epithelial.synthesize_cyclin_D_CDK46")
    obs = study.observation
    if "reporter_threshold" in row:
        if not obs.reporter or "threshold" not in obs.reporter:
            raise ValueError("A reporter threshold needs a threshold-based observation plan")
        obs = replace(obs, reporter={**obs.reporter, "threshold": row["reporter_threshold"]})
    obs = replace(obs, cell_readouts=tuple(dict.fromkeys((*obs.cell_readouts, *columns))),
                  transition_readouts=tuple(dict.fromkeys((*obs.transition_readouts, *columns))))
    study = replace(study, observation=obs, seeds=tuple(recipe["simulation_seeds"] if seeds is None else seeds),
                    files={**study.files, str(config): fingerprint(config)})
    for spread, asymmetric in product((False, True), repeat=2):
        mode = "lognormal" if spread else "constant_mean"
        draws = {}
        for pool, prior in fields.items():
            field = dict(unit="fmol", mean=prior["mean_fmol"], evidence="Synthetic plate inventory challenge")
            if spread:
                field.update(cv=prior["cv"], zero_fraction=prior.get("zero_fraction", 0))
            draws["pool_fmol." + pool] = field
        founders = FounderPlan.read(dict(source="synthetic", mode=mode, cell_type=cell, seed=recipe["plate_seed"],
                                         output=str((output / f"{mode}.csv").resolve()),
                                         fields=draws))
        protocol = replace(study.protocol, founders=founders)
        partition = "empirical" if asymmetric else "equal"
        rules = list(_partitions(spec, asymmetric))
        for blocked in ((False, True) if spec.get("block") else (False,)):
            label = f"{mode}-{partition}" + ("-blocked" if blocked else "")
            chemistry = {"division_partition": rules}
            replaces = ()
            if blocked:
                reaction = spec["block"]
                chemistry["reactions"] = [dict(name=reaction, rate=0)]
                replaces = (f"/cell_definitions/{cell}/phenotype/intracellular_chemistry/reactions/{reaction}/rate",)
            evidence = replace(protocol.evidence, status="synthetic", source=str(config),
                               method=f"{challenge} {label}. Paired sensitivity control with a fixed inventory.")
            settings = {"cell_definitions": [{"name": cell, "phenotype": {"intracellular_chemistry": chemistry}}]}
            overlay = Profile(name=label, revision="1", evidence=evidence, settings=settings,
                              parameters={}, replaces=replaces)
            yield label, replace(study, protocol=protocol, additional_profiles=(*study.additional_profiles, overlay))


def conserved_amount(directory, chemistry, moiety):
    """Count each molecular form once, including material removed with dead cells."""
    weights = {"chemical_pool_" + row["name"]: float(row["inventory"][moiety])
               for row in chemistry["species"] if moiety in row.get("inventory", {})}
    if not weights:
        raise ValueError(f"No molecular inventory for {moiety}")
    by_time = defaultdict(dict)
    for row in read_rows(directory / "material.csv"):
        key = row["quantity"]
        if key in weights and row["compartment"] in {"intracellular", "removed"}:
            by_time[float(row["time_min"])][row["compartment"], key] = weights[key] * float(row["fmol"])
    if 0 not in by_time:
        raise ValueError(f"Missing initial {moiety} inventory")
    initial = math.fsum(by_time[0].values())
    for time, forms in sorted(by_time.items()):
        if any(("intracellular", key) not in forms for key in weights):
            raise ValueError(f"Incomplete {moiety} measurements at {time} min")
        cells = math.fsum(forms["intracellular", key] for key in weights)
        removed = math.fsum(forms.get(("removed", key), 0) for key in weights)
        yield dict(time_min=time, initial_fmol=initial, cellular_fmol=cells, removed_fmol=removed,
                   residual_fmol=cells + removed - initial)


def first_differences(directory, columns):
    """Compare both sisters only while they are alive in the same generation."""
    grouped = defaultdict(list)
    for row in read_rows(directory / "lifetimes.csv"):
        if row["parent_id"]:
            grouped[row["parent_id"], row["parent_generation"]].append(row)
    links = defaultdict(list)
    results = []
    for (parent, generation), sisters in grouped.items():
        if len(sisters) != 2 or sisters[0]["start_min"] != sisters[1]["start_min"]:
            raise ValueError(f"Incomplete division of {parent}, generation {generation}")
        birth = float(sisters[0]["start_min"])
        end = min(float(s["end_min"]) for s in sisters)
        a, b = (s["cell_id"] for s in sisters)
        result = dict(mother_id=parent, mother_generation=generation, birth_min=birth,
                      first_common_sample_min=None, last_common_sample_min=None)
        result.update({"first_difference_min_" + key: None for key in columns})
        results.append(result)
        links[a].append((birth, end, b, result))
    for time, frame in groupby(read_rows(directory / "cell_readouts.csv"), key=lambda row: float(row["time"])):
        live = {row["ID"]: row for row in frame if float(row["dead"]) == 0}
        for a in live:
            for birth, end, b, result in links.get(a, ()):
                if not birth <= time < end or b not in live:
                    continue
                if result["first_common_sample_min"] is None:
                    result["first_common_sample_min"] = time
                result["last_common_sample_min"] = time
                for key in columns:
                    label = "first_difference_min_" + key
                    if result[label] is None and float(live[a][key]) != float(live[b][key]):
                        result[label] = time
    return results


def death_intervals(directory, protocol):
    """Count native death onsets between exchanges, including every generation once."""
    boundaries = sorted({protocol.treatment_min, protocol.end_min,
                         *(exchange.time_min for exchange in protocol.exchanges)})
    times = sorted(float(row["death_min"]) for row in read_rows(directory / "lifetimes.csv")
                   if row["death_min"])
    if times and not 0 <= times[0] <= times[-1] <= protocol.end_min:
        raise ValueError("Death outside the recorded protocol")
    if int(list(read_rows(directory / "reconciliation.csv"))[-1]["death_onset"]) != len(times):
        raise ValueError("Death times do not reconcile with the native event count")
    start = cursor = 0
    for end in boundaries:
        if end == 0:
            continue
        first = cursor
        # The frame at each exchange describes the well before the new medium.
        while cursor < len(times) and times[cursor] <= end:
            cursor += 1
        deaths = times[first:cursor]
        yield dict(start_min=start, end_min=end, start_since_dosing_min=start - protocol.treatment_min,
                   end_since_dosing_min=end - protocol.treatment_min, deaths=len(deaths),
                   first_death_min=deaths[0] if deaths else None, last_death_min=deaths[-1] if deaths else None)
        start = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Gross concentration table directory")
    parser.add_argument("plate", type=Path, help="Frozen phase, position and DNA measurements")
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=RECIPE)
    parser.add_argument("--challenge", required=True)
    parser.add_argument("--reserve-min", type=float, help="Synthetic free dNTP reserve for S-phase founders")
    parser.add_argument("--control", help="Named from-plating intervention from the selected challenge")
    parser.add_argument("--add-profile", type=Path, action="append", default=[], help="Overlay a versioned profile after the control")
    parser.add_argument("--readout", action="append", default=[], help="Additional cell and transition column")
    parser.add_argument("--arm", action="append", help="Select matched comparison arms by label")
    parser.add_argument("--well", action="append", help="Use selected protocol wells and their matching controls")
    parser.add_argument("--seed", action="append", type=int, help="Override only the simulator seeds")
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--temporary-snapshots", type=Path)
    args = parser.parse_args()
    recipe = read_input(args.config)
    clock = read_input(args.config.parent / recipe["cycle_recipe"])
    args.output.mkdir(parents=True)
    studies = dict(comparison(args.source, args.plate, args.output, args.challenge, config=args.config,
                              seeds=args.seed, control=args.control, reserve_min=args.reserve_min, wells=args.well,
                              add_profiles=args.add_profile, readouts=args.readout))
    arms = args.arm or list(studies)
    if len(arms) != len(set(arms)) or set(arms) - studies.keys():
        parser.error(f"Choose distinct arms from {list(studies)}")
    summary, by_generation = [], []
    for name in arms:
        study = studies[name]
        root = args.output / name
        study.run(root, executable=args.executable, backend=args.backend, revision=fingerprint(args.executable),
                  capacity=clock["capacity"], diagnostic=True, temporary_snapshots=args.temporary_snapshots)
        for case in study.resolve():
            identity = dict(arm=name, well=case.well.name, seed=case.seed, variant=case.variant,
                            plate_sha256=case.plating_sha256)
            result = compare_lifetimes(root / case.key, early_age_min=clock["early_age_min"],
                                       reporter=study.observation.reporter, interval_min=study.observation.interval_min)
            spec = recipe["challenges"][args.challenge]
            columns = ["chemical_pool_" + k for k in (*_fields(spec), *spec["readouts"])]
            columns.extend(spec.get("observables", ()))
            columns.extend(args.readout)
            directory = root / case.key
            write_rows(directory / "death_intervals.csv", death_intervals(directory, study.protocol))
            write_rows(directory / "first_differences.csv", first_differences(directory, columns))
            if "block" in spec and "pool" in spec:
                chemistry = case.model.get_cell_type(recipe["cell_type"]).phenotype.intracellular_chemistry
                write_rows(directory / "inventory.csv", conserved_amount(directory, chemistry._settings(), spec["pool"]))
            follow = study.observation.daughter_followup
            cohort = read_simulation(directory, dose_nM=case.well.doses_nM["drug"], well=case.well.name,
                                     variant=case.variant, replicate=case.well.replicate, seed=case.seed,
                                     treatment_min=study.protocol.treatment_min,
                                     latest_birth_min=follow["latest_birth_min"], age_min=follow["age_min"],
                                     reporter_threshold=study.observation.reporter["threshold"])
            summary.append({**identity, **result, **outcome_counts(cohort)})
            by_generation.extend({**identity, **row} for row in generations(root / case.key))
    write_rows(args.output / "outcomes.csv", summary)
    write_rows(args.output / "generations.csv", by_generation)


if __name__ == "__main__":
    main()
