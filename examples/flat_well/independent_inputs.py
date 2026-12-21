"""Independent biochemical checks. No Gross time series are read or fitted here."""

import argparse
import csv
import math
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

from physicell import Model, Snapshot
from physicell.study_profiles import canonical, fingerprint
from physicell.well_observations import write_rows

DCK_SOURCE = "https://doi.org/10.1371/journal.pone.0140741.t002"
PROTEIN_SOURCE = "https://doi.org/10.1021/acs.jproteome.6b00374.s003"
PROTEINS = ("SLC29A1", "SLC29A2", "SLC28A1", "SLC28A3", "CDA", "DCK", "CMPK1", "NME1", "NME2",
            "DCTD", "RRM1", "RRM2", "TP53", "CDKN1A", "CDKN1B", "CDC7", "DBF4", "BAX", "CYCS", "APAF1",
            "CASP9", "CASP3", "XIAP")


def au565_proteins(table):
    """Report the two labeled AU565 channels by exact protein-group gene tokens."""
    found = set()
    with ZipFile(table) as file:
        strings = ["".join(item.itertext()) for item in ET.fromstring(file.read("xl/sharedStrings.xml"))]
        with file.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in ET.iterparse(stream):
                if not row.tag.endswith("}row"):
                    continue
                index = int(row.get("r"))
                values = {c.get("r").rstrip("0123456789"):
                          strings[int(v.text)] if c.get("t") == "s" else v.text
                          for c in row if (v := c.find("{*}v")) is not None}
                row.clear()
                if index == 3 and [values[k] for k in ("I", "O", "S", "Y")] != ["AU565.1", "AU565.2"] * 2:
                    raise ValueError("Unexpected AU565 channel assignment")
                if index == 4 and (values["B"], values["I"]) != ("Gene.names", "Reporter.intensity.0"):
                    raise ValueError("Expected Huang et al. Table S1")
                genes = set(values.get("B", "").split(";"))
                for gene in sorted(genes.intersection(PROTEINS)):
                    found.add(gene)
                    yield {"gene": gene, "group": values["B"], "row": index, "unique_peptides": values.get("E"),
                           "AU565_1": values.get("I"), "AU565_2": values.get("O"), "count_1": values.get("S"),
                           "count_2": values.get("Y"), "units": "TMT reporter intensity", "source": PROTEIN_SOURCE}
    for gene in sorted(set(PROTEINS) - found):
        yield {"gene": gene, "group": "unresolved", "source": PROTEIN_SOURCE}


def transporter_bounds(doses_nM):
    """Relative overestimate of isolated Michaelis influx by its zero-concentration tangent."""
    for name, km_um in (("hCNT1", 24), ("hENT1", 160), ("hENT2", 740)):
        for dose in doses_nM:
            if not math.isfinite(dose) or dose < 0:
                raise ValueError("Use nonnegative concentrations in nM")
            yield {"transporter": name, "dose_nM": dose, "Km_uM": km_um,
                   "fraction_of_Vmax": dose / (1000 * km_um + dose),
                   "linear_limit_excess_fraction": dose / (1000 * km_um),
                   "source": "https://pubmed.ncbi.nlm.nih.gov/10547395/"}


def dck_model(positions):
    """Wild-type purified dCK initial-rate check in a 1 pL reference volume."""
    return Model(settings={
        "domain": {"x_min": 0, "x_max": 200, "y_min": 0, "y_max": 200, "z_min": -10, "z_max": 10,
                   "dx": 200, "dy": 200, "dz": 20, "use_2D": True},
        "overall": {"max_time": 0.005, "time_units": "min", "space_units": "micron",
                    "dt_diffusion": 0.01, "dt_phenotype": 0.01, "dt_mechanics": 0.01},
        "options": {"random_seed": 17},
        "save": {"full_data": {"interval": 0.01, "enable": True}},
        "microenvironment_setup": {"substrates": [{"name": "buffer", "units": "mM", "initial_condition": 0,
            "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0}}]},
        "cell_definitions": [{"name": "compartment", "ID": 0, "phenotype": {
            "cycle": {"code": 5, "phase_transition_rates": [{"start_index": 0, "end_index": 0, "value": 0}]},
            "death": [{"code": code, "death_rate": 0} for code in (100, 101)],
            "volume": {"total": 1000, "nuclear": 200, "fluid_fraction": 0.75},
            "intracellular_chemistry": {
                "record_fluxes": True,
                "species": [{"name": "dCK", "initial_fmol": 0.0003}, {"name": "parent", "inventory": {"drug": 1}},
                            {"name": "ATP", "initial_fmol": 4, "inventory": {"adenosine": 1}},
                            {"name": "product", "inventory": {"drug": 1}},
                            {"name": "ADP", "inventory": {"adenosine": 1}}],
                "reactions": [{"name": "activation", "law": "enzyme", "driver": "parent", "catalyst": "dCK",
                               "rate": 0.57 * 60, "half_mM": 46.7 / 1000,
                               "reactants": {"parent": 1, "ATP": 1}, "products": {"product": 1, "ADP": 1}}],
            }}}],
        "initial_conditions": {"cell_positions": {"type": "csv", "enabled": True, "filename": str(positions)}},
        "user_parameters": {"number_of_cells": {"type": "int", "value": 0}},
    })


def enzyme_check(folder, executable):
    """Verify the measured enzyme law. The native outputs are not independent biological observations."""
    concentrations = (0, 20, 46.7, 100, 250, 500, 1000)
    positions = folder / "concentrations.csv"
    with positions.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y", "z", "type", "pool_fmol.parent"))
        for i, concentration in enumerate(concentrations):
            writer.writerow((20 + i * 25, 100, 0, "compartment", concentration / 1000))
    model = folder / "model.yaml"
    model.write_text(dck_model(positions).to_yaml())
    with (folder / "run.log").open("x") as stream:
        subprocess.run([executable, model, "--capacity", "16", "--run-dir", folder / "native", "--snapshots", "on",
                        "--snapshot-format", "compact"], stdout=stream, stderr=subprocess.STDOUT, check=True)
    result = Snapshot(folder / "native/final.json")
    rates = result.cell_column("chemical_rate_compartment.activation")
    for cell, actual in zip(result.cell_column("ID"), rates, strict=True):
        concentration = concentrations[int(cell)]
        # Independently calculate in micromolar per second, then convert at the boundary.
        expected = 0.3 * 0.57 * concentration / (46.7 + concentration)
        measured = float(actual) * 1000 / 60
        if not math.isclose(measured, expected, rel_tol=2e-6, abs_tol=1e-10):
            raise ValueError(f"Unexpected initial rate at {concentration} micromolar")
        yield {"input_uM": concentration, "law_uM_per_s": expected, "native_uM_per_s": measured, "source": DCK_SOURCE}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--proteins", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    sources = {}
    if args.proteins:
        write_rows(args.output / "AU565-proteins.csv", au565_proteins(args.proteins))
        sources["Huang_Table_S1"] = fingerprint(args.proteins)
    if args.executable:
        write_rows(args.output / "activation.csv", enzyme_check(args.output, args.executable.resolve()))
        sources["engine"] = fingerprint(args.executable)
    write_rows(args.output / "transport-bounds.csv", transporter_bounds((0.25, 1, 2.5, 5, 10, 30, 100)))
    (args.output / "inputs.json").write_text(canonical(sources))


if __name__ == "__main__":
    main()
