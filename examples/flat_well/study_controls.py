"""Exercise one synthetic assay under independently changed physical or numerical inputs."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from physicell.experiments.arguments import study_parser
from physicell.study import WellStudy
from physicell.study_profiles import Profile, fingerprint, read_input
from physicell.well_observations import read_rows, write_rows

HERE = Path(__file__).parent

CONTROLS = HERE / "profiles/components/controls.yaml"
DESIGN = read_input(CONTROLS)
CONTROL_HASH = fingerprint(CONTROLS)
CASES = tuple(DESIGN["arms"])


def perturbation(reference, name):
    """Keep the reference immutable, including any later enzyme overrides."""
    if name not in CASES:
        raise ValueError(f"Unknown perturbation {name}")
    return _apply(deepcopy(reference), name, **DESIGN["arms"][name])


def _apply(study, name, *, protocol=None, observation=None, parameters=None, compound=None, condition=None,
           remove_readouts=(), add_readouts=(), clock_factors=None, substep_factor=1, apoptosis=None,
           disable_reactions=(), disable_compound_reactions=(), initial_mM=None, omit_fork_inputs=(),
           disable_synthesis=None, disable_incorporation=False):
    files = {**study.files, str(CONTROLS.resolve()): CONTROL_HASH}
    if bool(compound) != bool(condition):
        raise ValueError("Select a compound and its condition profile together")
    if compound:
        paths = [HERE / "profiles" / source for source in (compound, condition)]
        files.update({str(p.resolve()): fingerprint(p) for p in paths})
        study = replace(study, compound=Profile.from_yaml(paths[0]), condition=Profile.from_yaml(paths[1]))
    readouts = tuple(k for k in study.observation.cell_readouts if k not in remove_readouts)
    study = replace(study, files=files, protocol=replace(study.protocol, **(protocol or {})),
                    observation=replace(study.observation, cell_readouts=readouts + tuple(add_readouts),
                                        **(observation or {})))
    study = study.with_parameters(parameters, reason=name)
    settings = study.cell.settings
    cell = settings["cell_definitions"][0]
    phenotype = cell["phenotype"]
    chemistry = phenotype["intracellular_chemistry"]
    drug = study.compound.settings["cell_definitions"][0]["phenotype"]
    network = drug["intracellular_chemistry"]
    for clock, scale in (clock_factors or {}).items():
        settings["overall"][clock] *= scale
    if substep_factor != 1:
        chemistry["substeps"] *= substep_factor
    if apoptosis:
        chemistry["intrinsic_apoptosis"].update(apoptosis)
    for source, targets in ((network, disable_compound_reactions), (chemistry, disable_reactions)):
        for target in targets:
            next(r for r in source["reactions"] if r["name"] == target)["rate"] = 0
    for key, value in (initial_mM or {}).items():
        exchange = next(m for m in drug["metabolism"]["membrane"] if m["substrate"] == key)
        exchange["initial_concentration"] = value
    for key in omit_fork_inputs:
        del chemistry["replication"]["forks"][key]
    if disable_synthesis:
        for target in phenotype.get("protein_synthesis", {}).get("proteins", []):
            if target["name"] in disable_synthesis:
                target["synthesis_fmol_per_min"] = 0
        for reaction in chemistry["reactions"]:
            if reaction["name"] in disable_synthesis.values():
                reaction["rate"] = 0
    if disable_incorporation:
        # An explicit enzyme can still bind the analog when its turnover is zero.
        for profile in reversed((study.cell, study.compound, study.condition, *study.additional_profiles)):
            for definition in profile.settings.get("cell_definitions", ()):
                if definition["name"] == cell["name"]:
                    local = definition["phenotype"].get("intracellular_chemistry", {})
                    enzyme = local.get("replication", {}).get("forks", {}).get("polymerase", {})
                    if "analog_kcat_per_min" in enzyme:
                        enzyme["analog_kcat_per_min"] = 0
                        return study
        network["replication"]["analog_weight"] = 0
    return study


def summarize(run, label, study):
    for case in study.resolve():
        location = run / case.key
        ledger = list(read_rows(location / "bath.csv"))
        amounts = {r["quantity"]: float(r["fmol"]) for r in read_rows(location / "material.csv")
                   if r["compartment"] == "intracellular" and float(r["time_min"]) == DESIGN["sample_min"]}
        row = {"case": label, "well": case.well.name,
               "peak_residual_fmol": max(abs(float(r["residual_fmol"])) for r in ledger),
               "peak_cellular_fmol": max(float(r["cellular_fmol"]) for r in ledger),
               "end_cellular_fmol": float(ledger[-1]["cellular_fmol"])}
        for name in DESIGN["readouts"]:
            row[name + "_fmol"] = amounts.get(name, 0)
        yield row


def main():
    parser = study_parser(__doc__)
    parser.add_argument("--case", choices=CASES, action="append")
    args = parser.parse_args()
    reference = WellStudy.from_yaml(HERE / "study.yaml")
    rows = []
    for name in args.case or CASES:
        study = perturbation(reference, name)
        destination = args.output / name
        study.run(destination, executable=args.executable, backend=args.backend, revision=args.revision,
                  capacity=64, diagnostic=True)
        rows.extend(summarize(destination, name, study))
        print(name, rows[-1], flush=True)
    write_rows(args.output / "controls.csv", rows)


if __name__ == "__main__":
    main()
