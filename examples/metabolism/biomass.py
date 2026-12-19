"""Summarize HCT116 growth-coupled biomass demand evidence."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

EVIDENCE = Path(__file__).with_name("biomass_evidence.csv")
FLUXES = Path(__file__).with_name("gaglio_2020_fluxes.csv")


def load_evidence(path: Path = EVIDENCE) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _biomass_terms(reaction: str) -> dict[str, float]:
    left = reaction.split("->", 1)[0]
    terms = {}
    for term in left.split(" + "):
        coefficient, name = term.split("*", 1)
        terms[name.strip()] = float(coefficient)
    return terms


def biomass_demand_fractions(path: Path = FLUXES) -> dict:
    rows = [row for row in csv.DictReader(path.open(newline="", encoding="utf-8"))
            if row["condition"] == "HCT116 control"]
    biomass = next(row for row in rows if "-> Biomass" in row["reaction"])
    coefficients = _biomass_terms(biomass["reaction"])
    biomass_flux = float(biomass["flux"])
    biomass_upper = float(biomass["upper_bound"])
    exchanges = {}
    for row in rows:
        if ".E ->" not in row["reaction"]:
            continue
        metabolite = row["reaction"].split(".E", 1)[0].strip()
        flux = float(row["flux"])
        lower = float(row["lower_bound"]) if row["lower_bound"].strip() else 0.0
        upper = float(row["upper_bound"]) if row["upper_bound"].strip() else None
        if flux > 0:
            exchanges[metabolite] = {"flux": flux, "lower": lower, "upper": upper}
    fractions = []
    for metabolite in sorted(set(coefficients) & set(exchanges)):
        exchange = exchanges[metabolite]
        demand = coefficients[metabolite] * biomass_flux
        fractions.append({
            "metabolite": metabolite,
            "biomass_coefficient": coefficients[metabolite],
            "biomass_demand_point": demand,
            "measured_uptake_point": exchange["flux"],
            "uptake_lower": exchange["lower"],
            "uptake_upper": exchange["upper"],
            "biomass_fraction_of_uptake_point": demand / exchange["flux"],
            "biomass_fraction_upper_if_uptake_at_lower": (
                coefficients[metabolite] * biomass_upper / exchange["lower"]
                if exchange["lower"] > 0 else None
            ),
        })
    return {
        "biomass_flux": biomass_flux,
        "biomass_lower": float(biomass["lower_bound"]) if biomass["lower_bound"].strip() else 0.0,
        "biomass_upper": biomass_upper,
        "component_count": len(coefficients),
        "components": sorted(coefficients),
        "fractions": fractions,
    }


def method_audits() -> dict:
    return {
        "Gaglio 2020": {
            "source": "10.1186/s40170-020-00227-4, MOESM2.xlsx",
            "reported": "HCT116 control biomass reaction 15 components, flux 0.00012153 (bounds 0-0.00075465), arbitrary MFA units; fractions of measured uptake computed for shared exchange metabolites.",
            "missing_for_demand": "absolute flux units, complex lipids and nucleotides, measured HCT116 macromolecular composition and growth-associated allocation; totals cannot be converted to fmol/cell/h.",
        },
        "Moscardo Garcia 2021": {
            "source": "10.1016/j.isci.2021.103110, PMC8482493",
            "reported": "Seven published human biomass formulations benchmarked in CRC context-specific models; predicted HCT116 growth/essential genes depend on formulation; BOFdat used HeLa omics because human data access was restricted.",
            "missing_for_demand": "no experimentally measured HCT116 biomass composition or absolute biomass flux; formulation coefficients are model inputs, not measurements.",
        },
        "Mao 2018": {
            "source": "10.1371/journal.pcbi.1006469",
            "reported": "HCT116 doubling ~19 h monolayer / ~22 h spheroid fit; median cell volume 1.2 pL.",
            "missing_for_demand": "dry mass, macromolecular composition, and fraction of substrate uptake allocated to growth vs maintenance.",
        },
        "Shestov 2014": {
            "source": "10.7554/eLife.03342",
            "reported": "HCT116 2000 cells/400 uL low-glucose RPMI (750 uM), ~5 nmol glucose consumed in 24 h (~100 fmol/cell/h).",
            "missing_for_demand": "uptake includes maintenance and growth; no macromolecular composition or growth-coupled fraction.",
        },
    }


def literature_search() -> dict:
    return {
        "queries": [
            "(HCT116 AND biomass composition)",
            "(HCT116 AND macromolecular composition)",
            "(HCT116 AND dry weight AND (protein OR RNA OR DNA OR lipid))",
            "(HCT116 AND glycogen AND lactate AND intracellular)",
        ],
        "result": "No primary measurement of HCT116 macromolecular biomass composition was identified in the targeted Europe PMC pass; hits were reviews, model reconstruction papers, or unrelated systems.",
        "decision": "Keep biomass absolute demand data-blocked; reopen only with measured HCT116 protein/RNA/DNA/lipid/glycogen composition, dry mass, and absolute biomass flux or growth allocation.",
    }


def summarize(path: Path = EVIDENCE): 
    rows = load_evidence(path)
    demand = biomass_demand_fractions()
    return {
        "studies": sorted({row["study"] for row in rows}),
        "gaglio_hct116_control_biomass": demand,
        "method_audits": method_audits(),
        "literature_search": literature_search(),
        "decision": (
            "Evidence and Gaglio-network demand-fraction calculation only. The Gaglio "
            "biomass reaction has 15 components, omits complex lipids/nucleotides, and "
            "uses unstated arbitrary flux units; Moscardo Garcia 2021 shows predicted "
            "HCT116 growth depends on biomass formulation; Mao gives doubling time but "
            "no macromolecular composition. No growth-coupled biomass sink or rate is "
            "fitted or promoted to the engine."
        ),
        "next_measurements": [
            "Measure HCT116 macromolecular biomass composition (protein, RNA, DNA, lipid, glycogen) and absolute biomass flux.",
            "Separate maintenance from growth-associated glucose/glutamine/amino-acid demand in HCT116.",
            "Freeze a growth-rate held-out condition before fitting a biomass-demand sink.",
        ],
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/biomass-evidence.json"))
    args = parser.parse_args()
    result = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
