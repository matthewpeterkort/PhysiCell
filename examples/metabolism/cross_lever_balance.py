"""Cross-lever carbon/oxygen balance using measured HCT116 extracellular bounds."""

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.metabolism.glutamine import summarize as glutamine_summary
from examples.metabolism.respiration import (
    O2_FMOL_PER_CELL_H,
    stoichiometric_bound,
)

O2_PER_GLUTAMINE_FULL_OXIDATION = 4.5
CONDITIONS = {
    "Barnes 2020 untreated": (506.0, 995.6),
    "Grassian 2016 21% O2": (302.2, 498.6),
    "Grassian 2016 2% O2": (752.4, 1416.0),
}
HAO_GLUTAMINE = {"PIK3CA_WT": 76.8, "PIK3CA_mutant": 97.4}


def audit() -> dict:
    glutamine = glutamine_summary()
    glutamine_per_glucose = glutamine["ratios"]["glutamine_per_glucose"]
    conditions = {}
    for name, (glucose, lactate) in CONDITIONS.items():
        bound = stoichiometric_bound(glucose, lactate)
        scaled_glutamine = glutamine_per_glucose * glucose
        gap = bound["o2_gap_fmol_cell_h"]
        entry = {
            **bound,
            "gaglio_scaled_glutamine_uptake_fmol_cell_h": scaled_glutamine,
            "haos_absolute_glutamine_uptake_fmol_cell_h": HAO_GLUTAMINE,
            "required_glutamine_oxidation_fraction_if_gap_positive": {
                "from_hao_wt_2mM": gap / (O2_PER_GLUTAMINE_FULL_OXIDATION * HAO_GLUTAMINE["PIK3CA_WT"]) if gap > 0 else None,
                "from_hao_mutant_2mM": gap / (O2_PER_GLUTAMINE_FULL_OXIDATION * HAO_GLUTAMINE["PIK3CA_mutant"]) if gap > 0 else None,
                "from_gaglio_scaled_ratio": gap / (O2_PER_GLUTAMINE_FULL_OXIDATION * scaled_glutamine) if gap > 0 else None,
            },
            "interpretation": (
                "Residual oxygen gap after assigning all lactate carbon to glucose; positive gap requires other oxidative substrate or altered assay/transfer assumptions; negative gap means residual glucose alone exceeds the Mao oxygen bound."
            ),
        }
        conditions[name] = entry
    return {
        "o2_max_fmol_cell_h": O2_FMOL_PER_CELL_H,
        "glutamine_per_glucose_ratio": glutamine_per_glucose,
        "o2_per_glutamine_full_oxidation": O2_PER_GLUTAMINE_FULL_OXIDATION,
        "conditions": conditions,
        "unresolved_sinks": [
            "glutamine oxidation fraction (Hao absolute uptake at 2 mM vs Gaglio-scaled flux ratio materially changes required fraction)",
            "fatty-acid oxidation",
            "lactate recycling/oxidation",
            "biomass and other carbon sinks",
            "assay geometry, oxygen measurement, and cross-study condition differences",
            "no measured ATP production/P/O ratio, so ATP balance cannot close",
        ],
        "decision": (
            "Cross-lever carbon/oxygen bound only; differences across studies and unknown substrate allocations prevent fitting or promoting ATP coupling or glutamine oxidation in the engine. Named sinks remain unresolved and no ATP/P/O parameter is assumed."
        ),
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/cross-lever-balance.json"))
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
