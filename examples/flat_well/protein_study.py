"""Generate synthetic matched wells for protein and precursor renewal controls."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from physicell.model import Model
from physicell.study import WellStudy
from physicell.study_profiles import Profile, read_input

if __package__:
    from .protein_profile import INVENTORIES, Renewal, renewal_profile, renewal_recipe
else:
    from protein_profile import INVENTORIES, Renewal, renewal_profile, renewal_recipe

HERE = Path(__file__).parent
MEDIUM = read_input(HERE / "profiles/components/renewal.yaml")["medium_mM"]
COMPOUNDS = ("gemcitabine", "palbociclib")
ROUTE_NAMES = ("protein", "cdp", "adenylate")


@dataclass(frozen=True)
class ProteinStudyCase:
    """A standalone native model and its matched comparison identity."""

    name: str
    pair: str
    compound: str
    renewal: Renewal
    arm: str
    input_root: Path
    settings: dict

    def yaml(self) -> str:
        return Model(settings=self.settings, input_root=self.input_root).to_yaml()


def renewal_matrix() -> tuple[Renewal, ...]:
    return tuple(Renewal(*flags) for flags in itertools.product((False, True), repeat=3))


def _study_for_compound(compound: str) -> WellStudy:
    if compound not in COMPOUNDS:
        raise ValueError(f"Unknown compound {compound!r}")
    study = WellStudy.from_yaml(HERE / "study.yaml")
    if compound == "gemcitabine":
        return study
    profiles = HERE / "profiles"
    return replace(study,
        compound=Profile.read(read_input(profiles / "palbociclib.yaml")),
        condition=Profile.read(read_input(profiles / "palbociclib-numerical.yaml")),
    )


def paired_study(compound: str = "gemcitabine", renewal: Renewal = Renewal(True, True, True), *,
                 amino_acids: float | None = None, fuel: bool = True, sustained: bool = False,
                 **controls) -> WellStudy:
    """Run the short pulse and washout pair with separate cell and compound inputs."""
    base = _study_for_compound(compound)
    cell = renewal_profile(base.cell, renewal, sustained=sustained, **controls)
    exchanges = []
    for exchange in base.protocol.exchanges:
        fresh = renewal_recipe(dosing=True) if sustained else {name: value * 1e6 for name, value in MEDIUM.items()}
        if amino_acids is not None:
            fresh["amino_acids"] = amino_acids * 1e6
        if not fuel and exchange.time_min < 60:
            fresh.update(glucose=0, oxygen=0)
        exchanges.append(replace(exchange, fresh_nM={**fresh, **exchange.fresh_nM}))
    readouts = tuple(key for key in base.observation.cell_readouts
                     if compound == "gemcitabine" or not key.startswith("chemical_pool_dFd"))
    return replace(base, cell=cell, observation=replace(base.observation, cell_readouts=readouts),
                   protocol=replace(base.protocol, exchanges=tuple(exchanges)), inventories=INVENTORIES)


def build_case(compound: str, renewal: Renewal, *, dose_nM: float = 0, arm: str = "base",
               pair: str | None = None, **controls) -> ProteinStudyCase:
    if not math.isfinite(dose_nM) or dose_nM < 0:
        raise ValueError("Use a finite nonnegative drug dose")
    study = paired_study(compound, renewal, **controls)
    vehicle, exposure = study.protocol.wells
    wells = (replace(exposure, doses_nM={"drug": dose_nM}), vehicle)
    study = replace(study, protocol=replace(study.protocol, wells=wells))
    settings = next(study.resolve()).model.settings
    pair_name = pair or f"{compound}-{renewal.label}"
    return ProteinStudyCase(f"{pair_name}-{arm}", pair_name, compound, renewal, arm, study.input_root, settings)


def generation_study(compound: str = "gemcitabine", renewal: Renewal = Renewal(True, True, True),
                     *, early_only: bool = False, **controls) -> WellStudy:
    """Follow one G1 founder and its descendants with finite nutrients and no drug."""
    base = _study_for_compound(compound)
    cell = renewal_profile(base.cell, renewal, sustained=True, **controls)
    chemistry = cell.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    generation = read_input(HERE / "profiles/components/controls.yaml")["generation"]
    next(pool for pool in chemistry["species"] if pool["name"] == "CDC7")["initial_fmol"] = generation["initial_CDC7_fmol"]
    if early_only:
        forks = chemistry["replication"]["forks"]
        del forks["late_kinase"], forks["late_firing_per_mM_min"]
    changes = tuple(replace(base.protocol.exchanges[0], time_min=t, fresh_nM=renewal_recipe(dosing=True))
                    for t in generation["exchanges_min"])
    protocol = replace(base.protocol, name="synthetic-renewal-generations", plated_cells=generation["plated_cells"], positions=None,
                       volumes_ml=(generation["volume_ml"],), initial_nM=renewal_recipe(dosing=False),
                       treatment_min=changes[0].time_min,
                       exchanges=changes, end_min=generation["end_min"], wells=(base.protocol.wells[0],))
    observation = replace(base.observation, interval_min=generation["interval_min"], fields=(), density=None, holdouts=(),
                          cell_readouts=("current_phase", "total_volume", "chemical_pool_ATP", "chemical_pool_ADP",
                                         "chemical_pool_CDP", "chemical_pool_dCTP", "chemical_pool_CDK2",
                                         "chemical_pool_CDC7_immature", "chemical_pool_CDC7", "chemical_pool_RNR",
                                         "mcm_phosphorylated_fraction", "fired_origins", "replication_progress"))
    return replace(base, protocol=protocol, cell=cell, observation=observation, inventories=INVENTORIES)


def renewal_cases(compounds: tuple[str, ...] = COMPOUNDS,
                  *, size_basis: Literal["total", "solid"] = "solid") -> tuple[ProteinStudyCase, ...]:
    cases = []
    dose_nM = read_input(HERE / "profiles/components/controls.yaml")["challenge_nM"]
    for compound, renewal in itertools.product(compounds, renewal_matrix()):
        for arm, dose in (("vehicle", 0), ("dose", dose_nM)):
            cases.append(build_case(compound, renewal, dose_nM=dose, size_basis=size_basis,
                                    arm=arm, pair=f"{compound}-{renewal.label}"))
    return tuple(cases)


def control_cases(compounds: tuple[str, ...] = COMPOUNDS,
                  *, size_basis: Literal["total", "solid"] = "solid") -> tuple[ProteinStudyCase, ...]:
    controls = read_input(HERE / "profiles/components/controls.yaml")
    full = Renewal(True, True, True)
    cases = []
    for compound, intervention in itertools.product(compounds, (
        "amino_acid_supply", "fuel_supply", "shared_capacity", "target_specific",
        "background_demand", "recycling", "maturation", "maintenance_feedback",
    )):
        pair = f"{compound}-{intervention}"
        for arm in ("control", "changed"):
            changed = arm == "changed"
            options = {"turnover": False} if intervention == "amino_acid_supply" else {}
            if intervention == "amino_acid_supply":
                options["amino_acids"] = 0 if changed else MEDIUM["amino_acids"]
            elif intervention == "fuel_supply":
                options["fuel"] = not changed
            elif intervention == "shared_capacity":
                options.update(sustained=True, translation_inhibitor=controls["translation_inhibitor_mM"] if changed else 0)
            elif intervention == "target_specific":
                options.update(sustained=True, translation_inhibitor=controls["translation_inhibitor_mM"] if changed else 0,
                               target_inhibitor=changed)
            elif intervention == "background_demand":
                options["background_rate"] = controls["background_fmol_per_min"] if changed else None
            elif intervention == "recycling":
                options["recycling_fraction"] = controls["recycling_fraction"] if changed else None
            elif intervention == "maturation":
                options["maturation_rate"] = 0 if changed else None
            elif intervention == "maintenance_feedback":
                options.update(fuel=False, maintenance_feedback=not changed)
            cases.append(build_case(compound, full, size_basis=size_basis, arm=arm,
                                    pair=pair, **options))
    return tuple(cases)


def export_suite(output: Path, *, suite: Literal["renewal", "controls", "all"] = "all",
                 compounds: tuple[str, ...] = COMPOUNDS,
                 size_basis: Literal["total", "solid"] = "solid",
                 executable: Path | None = None) -> tuple[ProteinStudyCase, ...]:
    cases = ()
    if suite in {"renewal", "all"}:
        cases += renewal_cases(compounds, size_basis=size_basis)
    if suite in {"controls", "all"}:
        cases += control_cases(compounds, size_basis=size_basis)
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for case in cases:
        model_path = output / f"{case.name}.yaml"
        model_path.write_text(case.yaml(), encoding="utf-8")
        validation = "not_requested"
        if executable is not None:
            result = subprocess.run([str(executable), "--validate", str(model_path)],
                                    capture_output=True, text=True, check=False)
            validation = "valid" if result.returncode == 0 else "invalid"
            (output / f"{case.name}.validation.log").write_text(
                result.stdout + result.stderr, encoding="utf-8")
            if result.returncode:
                raise RuntimeError(f"Native validation failed for {model_path}: {result.stderr.strip()}")
        manifest.append({"name": case.name, "pair": case.pair, "compound": case.compound,
                         "renewal": dict(zip(ROUTE_NAMES, case.renewal.values, strict=True)),
                         "arm": case.arm, "model": model_path.name, "native_validation": validation})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (output / "cases.csv").open("w", newline="", encoding="utf-8") as stream:
        columns = ("name", "pair", "compound", *ROUTE_NAMES, "arm", "model", "native_validation")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in manifest:
            writer.writerow({key: row[key] for key in ("name", "pair", "compound", "arm", "model",
                                                        "native_validation")} | row["renewal"])
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=("renewal", "controls", "all"), default="all")
    parser.add_argument("--compound", choices=(*COMPOUNDS, "both"), default="both")
    parser.add_argument("--size-basis", choices=("total", "solid"), default="solid")
    parser.add_argument("--executable", type=Path, help="Validate each exported model with the native CLI")
    run = parser.add_mutually_exclusive_group()
    run.add_argument("--run-pair", action="store_true", help="Run the full-renewal pair and record material balances")
    run.add_argument("--run-matrix", action="store_true", help="Run all eight renewal pairs with material balances")
    run.add_argument("--run-generations", action="store_true",
                     help="Run the eight vehicle controls from a G1 founder through daughter follow-up")
    parser.add_argument("--temporary-snapshots", type=Path, metavar="DIR",
                        help="Use scratch for frames and discard them after analysis. Keep events and tables.")
    parser.add_argument("--backend")
    parser.add_argument("--revision")
    args = parser.parse_args()
    compounds = COMPOUNDS if args.compound == "both" else (args.compound,)
    if args.run_pair or args.run_matrix or args.run_generations:
        if not (args.executable and args.backend and args.revision):
            parser.error("Running the study requires --executable, --backend and --revision")
        routes = (Renewal(True, True, True),) if args.run_pair else renewal_matrix()
        build = generation_study if args.run_generations else paired_study
        for compound, renewal in itertools.product(compounds, routes):
            study = build(compound, renewal, size_basis=args.size_basis)
            destination = args.output / compound
            if not args.run_pair:
                destination /= renewal.label
            print(study.run(destination, executable=args.executable, backend=args.backend,
                            revision=args.revision, capacity=64, diagnostic=True,
                            temporary_snapshots=args.temporary_snapshots))
        return
    cases = export_suite(args.output, suite=args.suite, compounds=compounds,
                         size_basis=args.size_basis, executable=args.executable)
    print(f"Exported {len(cases)} synthetic {args.suite} cases to {args.output}")


if __name__ == "__main__":
    main()
