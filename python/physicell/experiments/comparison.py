"""Pair named interventions against one study and read back the saved ledgers."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

from ..composition.sources import resolve_input
from ..config_schema import validate_config
from ..study_profiles import canonical, read_input

if TYPE_CHECKING:
    from ..study import WellStudy


def check_labels(cases):
    if not cases or not isinstance(cases, Mapping):
        raise ValueError("Supply named study arms")
    for name, edits in cases.items():
        if not isinstance(name, str) or not re.fullmatch("[A-Za-z0-9_-]+", name) or not isinstance(edits, Mapping):
            raise ValueError(f"Invalid comparison case {name!r}")


@dataclass(frozen=True)
class Comparison:
    study: WellStudy
    cases: Mapping[str, Mapping]

    def __post_init__(self):
        if not isinstance(self.cases, Mapping) or self.cases.get("reference") != {}:
            raise ValueError("Supply an unchanged reference case")
        check_labels(self.cases)

    @classmethod
    def from_yaml(cls, path):
        from ..study import WellStudy

        source, record = resolve_input(path)
        spec = read_input(record)
        spec.pop("records", None)
        spec.pop("plates", None)
        validate_config(spec, "experiment", "comparison", source=str(record))
        baseline = spec.pop("baseline", {})
        if set(spec) not in ({"study", "factors"}, {"study", "cases"}) or not isinstance(baseline, Mapping):
            raise ValueError("A comparison needs a study and either cases or factors")
        study = WellStudy.from_yaml(source.parent / spec["study"])
        study = study.with_parameters(baseline, reason=f"{source.name} baseline")
        if "factors" in spec:
            return cls.factorial(study, spec["factors"])
        return cls(study, spec["cases"])

    @classmethod
    def factorial(cls, study, factors):
        """Build the control, each single intervention and every two-factor combination."""
        if not isinstance(factors, Mapping) or not factors or "reference" in factors:
            raise ValueError("Supply named non-reference interventions")
        cases = {"reference": {}, **factors}
        for label, settings in factors.items():
            if not isinstance(settings, Mapping) or not settings:
                raise ValueError(f"Missing changes for {label}")
        for a, b in combinations(factors, 2):
            overlap = factors[a].keys() & factors[b].keys()
            if overlap:
                raise ValueError(f"Factors {a} and {b} both change {sorted(overlap)}")
            label = f"{a}__{b}"
            if label in cases:
                raise ValueError(f"Ambiguous pair name {label}")
            cases[label] = {**factors[a], **factors[b]}
        return cls(study, cases)

    def studies(self):
        for name, changes in self.cases.items():
            yield name, self.study.with_parameters(changes, reason=name)

    def preview(self, *, capacity, precision):
        """Yield each case in simulation order, without starting the engine."""
        for label, study in self.studies():
            for case in study.resolve():
                coverage = case.coverage
                yield dict(case=label, path=case.key, plate=case.plating_sha256, seed=case.seed,
                           replicate=case.well.replicate, changes=coverage["changes"],
                           values=coverage["resolved"], consumers=coverage["locations"],
                           missing=coverage["missing"], provisional=coverage["provisional"],
                           sample_min=study.observation.interval_min, readouts=study.observation.cell_readouts,
                           chemistry=case.model.inspect_chemistry(capacity=capacity, precision=precision))

    def run(self, output, **options):
        """Require every native input to pass validation before launching the first well."""
        return run_studies(self.studies(), output, self.cases, matched=True, **options)


def run_studies(studies, output, cases, *, matched, **options):
    root = Path(output).resolve()
    root.mkdir(parents=True)
    plans = {name: study.prepare(root / name, **options) for name, study in studies}
    if matched:
        reference = None
        for name, prepared in plans.items():
            rows = json.loads((prepared.root / "study.json").read_text())["cases"]
            pairing = [(c["path"], c["replicate"], c["plating_input"], c["volume_ml"]) for c in rows]
            if reference is None:
                reference = pairing
            if pairing != reference:
                raise ValueError(f"Unmatched wells, plates, seeds or variants in {name}")
    for plan in plans.values():
        plan.execute()
    result = root / "comparison.json"
    result.write_text(canonical({"case_receipts": True, "cases": cases, "matched": matched,
                                 "studies": {k: v.manifest_hash for k, v in plans.items()}}))
    return result
