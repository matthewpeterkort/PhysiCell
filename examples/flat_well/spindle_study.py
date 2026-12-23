"""Keep mitotic timing, attachment, error correction and intrinsic execution separate."""

import argparse
from copy import deepcopy
from pathlib import Path

from physicell import Model
from physicell.lineage import WellHistory, read_events
from physicell.study_profiles import read_input
from physicell.well_observations import write_rows

if __package__:
    from .assay_case import HERE, frames, run_case
else:
    from assay_case import HERE, frames, run_case

CONFIG = HERE / "profiles/components/spindle-controls.yaml"


def challenge(config, label):
    arm = config["arms"][label]
    data = read_input(HERE / config["model"])
    cell = data["cell_definitions"][0]["phenotype"]
    chemistry = cell["intracellular_chemistry"]
    gate = chemistry["mitosis"]
    clock = data["overall"]
    clock["max_time"] = config["end_min"] - clock["dt_diffusion"] / 2
    if "support_mM" in arm:
        field = next(s for s in data["microenvironment_setup"]["substrates"] if s["name"] == config["support"])
        if "restore_min" in arm:
            data["medium_schedule"] = [dict(time=arm["restore_min"], substrate=field["name"],
                                             fraction=1, concentration=field["initial_condition"])]
        field["initial_condition"] = arm["support_mM"]
    if "duration_min" in arm:
        duration = next(d for d in cell["cycle"]["phase_durations"] if d["index"] == gate["phase"])
        duration["value"] = arm["duration_min"]
    gate.update(arm.get("mitosis", {}))
    if arm.get("no_slip"):
        gate.pop("slippage")
    if arm.get("disable"):
        chemistry.pop("mitosis")
    if "trigger" in arm:
        death = deepcopy(config["death"])
        trigger = deepcopy(config["triggers"][arm["trigger"]])
        if arm.get("block"):
            trigger["rate"] = 0
        if arm.get("observe"):
            death["execution"].update(mode="observe")
            death["execution"].pop("target_sites")
        chemistry["species"].extend(death["species"])
        chemistry["reactions"].extend([trigger, death["pores"]])
        chemistry["intrinsic_apoptosis"] = death["execution"]
    result = Model(settings=data, input_root=HERE.parents[1])
    result.validate()
    return result


def run(output, executable, config=CONFIG):
    controls = read_input(config)
    summary = []
    for name, arm in controls["arms"].items():
        path = output / name
        final = run_case(path, executable, challenge(controls, name), controls["capacity"])
        initial = next(frames(path))
        history = WellHistory(initial.cell_column("ID"), initial.cell_column("dead"), read_events(path / "native"))
        count = history.reconcile(final.simulation_time, final.cell_column("ID"), final.cell_column("dead"))
        events = history.events
        changes = {k: next((e.time for e in events if e.kind == k), None)
                   for k in ("division", "mitotic_slippage", "cytokinesis_failure", "missegregation",
                             "apoptosis_commitment", "death_onset")}
        terminal = sum(final.cell_column("dna_nucleotide"))
        summary.append(dict(arm=name, **count, **{k + "_min": v for k, v in changes.items()},
                            dna_fmol=terminal, free_fmol=sum(final.cell_column("chemical_pool_dNTP")),
                            protein_fmol=sum(final.cell_column("chemical_pool_tracer_protein")),
                            lesion_count=sum(final.cell_column("dna_lesions")),
                            units=None if arm.get("disable") else sum(final.cell_column("chromosome_units"))))
    write_rows(output / "summary.csv", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--executable", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.executable, args.config)
