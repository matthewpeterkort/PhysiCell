"""Exercise one synthetic assay under independently changed physical or numerical inputs."""

import argparse
import csv
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from physicell.study import WellStudy
from physicell.study_profiles import Profile, read_input
from physicell.well_observations import write_rows

HERE = Path(__file__).parent


def perturbation(reference, name):
    """One intervention per variant, retaining the same paired vehicle and seed."""
    protocol, observation = reference.protocol, reference.observation
    if name == "empty":
        return replace(reference, protocol=replace(protocol, plated_cells=0, positions=None))
    if name == "palbociclib":
        profiles = HERE / "profiles"
        readouts = [key for key in observation.cell_readouts if "dFd" not in key]
        return replace(reference, compound=Profile.read(read_input(profiles / "palbociclib.yaml")),
                       condition=Profile.read(read_input(profiles / "palbociclib-numerical.yaml")),
                       observation=replace(observation, cell_readouts=(*readouts, "chemical_pool_inhibited_D_CDK")))
    if name == "finer_images":
        return replace(reference, observation=replace(observation, interval_min=1))
    if name == "mesh":
        return replace(reference, protocol=replace(protocol, mesh_xy=(2, 2)))
    study = deepcopy(reference)
    settings = study.cell.settings
    phenotype = settings["cell_definitions"][0]["phenotype"]
    chemistry = phenotype["intracellular_chemistry"]
    compound = study.compound.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    params = study.condition.parameters
    if name == "finer_chemistry":
        chemistry["substeps"] *= 2
    elif name in ("finer_diffusion", "finer_phenotype"):
        settings["overall"]["dt_diffusion"] *= 0.5
        if name == "finer_phenotype":
            settings["overall"]["dt_phenotype"] *= 0.5
    elif name == "closed":
        for side in ("influx", "efflux"):
            params[side] = replace(params[side], values=(0,))
    elif name in ("transport", "no_activation", "influx_only", "efflux_only"):
        params["activation"] = replace(params["activation"], values=(0,))
        if name != "no_activation":
            reactions = compound["reactions"]
            next(r for r in reactions if r["name"] == "deamination")["rate"] = 0
        if name == "influx_only":
            params["efflux"] = replace(params["efflux"], values=(0,))
        if name == "efflux_only":
            params["influx"] = replace(params["influx"], values=(0,))
            study.compound.settings["cell_definitions"][0]["phenotype"]["metabolism"]["membrane"][0].update(
                initial_concentration=read_input(HERE / "profiles/components/controls.yaml")["efflux_initial_mM"])
    elif name == "no_RNR_binding":
        reactions = compound["reactions"]
        next(r for r in reactions if r["name"] == "inhibit_RNR")["rate"] = 0
    elif name == "no_incorporation":
        # Disable incorporation at the enzyme when an analog can still bind.
        # Select the last explicit override in the same order as WellStudy.
        for profile in reversed((study.cell, study.compound, study.condition, *study.additional_profiles)):
            for cell in profile.settings.get("cell_definitions", ()):
                if cell["name"] != settings["cell_definitions"][0]["name"]:
                    continue
                network = cell["phenotype"].get("intracellular_chemistry", {})
                enzyme = network.get("replication", {}).get("forks", {}).get("polymerase", {})
                if "analog_kcat_per_min" in enzyme:
                    enzyme["analog_kcat_per_min"] = 0
                    return study
        compound["replication"]["analog_weight"] = 0
    elif name in ("early_route", "late_route"):
        fork = chemistry["replication"]["forks"]
        if name == "early_route":
            for key in ("late_kinase", "late_firing_per_mM_min"):
                fork.pop(key)
        else:
            for key in ("licensing_kinase", "early_kinase", "early_firing_per_mM_min",
                        "initial_phosphorylated", "phosphorylation_per_mM_min", "dephosphorylation_per_min"):
                fork.pop(key)
    elif name in ("execution", "no_pore", "execution_fine"):
        sites = read_input(HERE / "profiles/components/controls.yaml")["execution_target_sites"]
        chemistry["intrinsic_apoptosis"].update(mode="last_site_cleavage", target_sites=sites)
        if name == "no_pore":
            next(r for r in chemistry["reactions"] if r["name"] == "assemble_pore")["rate"] = 0
        if name == "execution_fine":
            chemistry["substeps"] *= 2
    elif name == "no_p53_response":
        for target in phenotype.get("protein_synthesis", {}).get("proteins", []):
            if target["name"] in ("p21", "BH3"):
                target["synthesis_fmol_per_min"] = 0
        for reaction in chemistry["reactions"]:
            if reaction["name"] in ("p21_synthesis", "BH3_induction"):
                reaction["rate"] = 0
    elif name != "full":
        raise ValueError(f"Unknown perturbation {name}")
    return study


def summarize(run, label, study):
    for case in study.resolve():
        location = run / case.key
        with (location / "bath.csv").open() as stream:
            ledger = list(csv.DictReader(stream))
        with (location / "material.csv").open() as stream:
            amounts = {(float(r["time_min"]), r["quantity"]): float(r["fmol"]) for r in csv.DictReader(stream)
                       if r["compartment"] == "intracellular"}
        at = 120
        row = {"case": label, "well": case.well.name,
               "peak_residual_fmol": max(abs(float(r["residual_fmol"])) for r in ledger),
               "peak_cellular_fmol": max(float(r["cellular_fmol"]) for r in ledger),
               "end_cellular_fmol": float(ledger[-1]["cellular_fmol"])}
        for name in ("membrane_drug", "chemical_pool_dFdCTP", "chemical_pool_RNR_adduct", "chemical_pool_dCTP",
                     "chemical_pool_inhibited_D_CDK", "dna_analog", "dna_nucleotide"):
            row[name + "_fmol"] = amounts.get((at, name), 0)
        yield row


CASES = ("empty", "closed", "transport", "influx_only", "efflux_only", "no_activation", "full",
         "no_RNR_binding", "no_incorporation", "early_route", "late_route", "no_p53_response", "palbociclib",
         "execution", "execution_fine", "no_pore", "finer_chemistry", "finer_diffusion", "finer_phenotype", "finer_images", "mesh")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--revision", required=True)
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
