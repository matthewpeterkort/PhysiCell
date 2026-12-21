"""Recompute the two independent measurement checks in the drug-response plan."""

import argparse
from pathlib import Path

import numpy as np
from physicell.microscopy import aligned_values
from physicell.well_observations import write_rows


def density_reference(cells, wells):
    """Fan and Meyer fixed-cell IFdata with the published DNA gate and density edges."""
    dna = np.log2(np.maximum(1, cells[:, 2] * cells[:, 3]))
    gate = (dna > 20.1) & (dna < 20.9)
    sample, names = cells[gate], np.asarray(wells)[gate]
    high = np.log2(np.maximum(1, sample[:, 4])) > 9
    d1, p27 = np.maximum(1, sample[:, 5]), np.maximum(1, sample[:, 6])
    rho = sample[:, 9]
    bins, pairs = [], []
    edges = np.linspace(0, 0.3, 20)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        take = (rho >= a) & ((rho <= b) if i == len(edges) - 2 else (rho < b))
        if take.sum() >= 50:
            bins.append({"bin": i + 1, "low": a, "high": b, "cells": take.sum(),
                         "pRb_high": high[take].sum(), "pct_pRb_high": high[take].mean() * 100,
                         "median_D1_RFU": np.median(d1[take]), "median_p27_RFU": np.median(p27[take]),
                         "wells": len(set(names[take]))})
    for name in sorted(set(names)):
        eligible = (names == name) & (rho >= 0) & (rho <= 0.3)
        if not eligible.any():
            continue
        center = np.median(rho[eligible])
        row = {"well": name, "median_rho": center}
        for label, selected in (("low", eligible & (rho < center)), ("high", eligible & (rho >= center))):
            row[label + "_cells"] = selected.sum()
            if selected.any():
                row[f"pRb_{label}_density"] = high[selected].mean()
                row[f"D1_{label}_density"] = np.median(d1[selected])
                row[f"p27_{label}_density"] = np.median(p27[selected])
        pairs.append(row)
    return bins, pairs, {"input": len(cells), "DNA_gate": gate.sum(), "plotted": sum(b["cells"] for b in bins)}


def fan(source, output):
    from scipy.io import loadmat

    rows, names = [], []
    for r in range(2, 8):
        for c in (4, 5):
            for field in range(1, 37):
                well = f"{r}_{c}"
                table = loadmat(source / f"{well}_{field}.mat", variable_names=["IFdata"])["IFdata"]
                rows.append(table)
                names.extend([well] * len(table))
    bins, pairs, counts = density_reference(np.concatenate(rows), names)
    write_rows(output / "density-bins.csv", bins)
    write_rows(output / "density-by-well.csv", pairs)
    return counts


def kinase_tracks(poi, ratios, good):
    """Upadhya et al. A008, with MATLAB frame indices and 12-minute sampling."""
    eligible = good.ravel().astype(bool) & (poi[:, 0] >= 0) & (poi[:, 0] <= 20 * 5)
    times = np.arange(ratios.shape[1]) * 12
    for i in np.flatnonzero(eligible):
        birth = (poi[i, 0] - 1) * 12
        onset = (poi[i, 2] - 1) * 12
        if np.isfinite(onset) and (onset % 12 or not 0 <= onset <= times[-1]):
            raise ValueError("Unexpected S-onset marker index")
        offsets = (-60, 0, 60)
        values = aligned_values(times, ratios[i], birth=birth, onset=onset, offsets=offsets, end=times[-1])
        yield {"record": i + 1, "mitosis_min": birth, "onset_min": onset if np.isfinite(onset) else None,
               **{f"ratio_{d}": float(v) if np.isfinite(v) else None for d, v in zip(offsets, values, strict=True)}}


def upadhya(source, output):
    import h5py

    summary = []
    with h5py.File(source, "r") as file:
        for index, label in enumerate(("vehicle", "CDK46i")):
            def read(key):
                return file[file["S"][key][()].ravel()[index]][()].T

            rows = list(kinase_tracks(read("POI"), read("cdk"), read("goodCdk")))
            write_rows(output / f"kinase-{label}.csv", rows)
            selected = [r for r in rows if r["onset_min"] is not None]
            onset = [r["ratio_0"] for r in selected if r["ratio_0"] is not None]
            pairs = [r for r in selected if r["ratio_-60"] is not None and r["ratio_0"] is not None]
            q1, median, q3 = np.quantile(onset, [0.25, 0.5, 0.75])
            summary.append({"condition": label, "eligible": len(rows), "onset": len(selected),
                            "finite": len(onset), "q1": q1, "median": median, "q3": q3, "paired": len(pairs),
                            "higher_earlier": sum(r["ratio_-60"] > r["ratio_0"] for r in pairs)})
    write_rows(output / "kinase-summary.csv", summary)
    return summary


def ferrick(source, output):
    """Read Figure 2a/b at the original matched density bins. Preserve missing entries."""
    import xml.etree.ElementTree as ET
    import zipfile

    records = []
    with zipfile.ZipFile(source) as archive:
        sheets = ET.fromstring(archive.read("xl/workbook.xml")).find("{*}sheets")
        if sheets[2].get("name") != "Figure2":
            raise ValueError("Unexpected Ferrick source workbook")
        strings = ["".join(s.itertext()) for s in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet3.xml")).find("{*}sheetData")
        for row in sheet:
            if not 5 <= int(row.get("r")) <= 24:
                continue
            values = {c.get("r").rstrip("0123456789"): strings[int(v.text)] if c.get("t") == "s" else float(v.text)
                      for c in row if (v := c.find("{*}v")) is not None}
            for condition, cols in (("WT", "BCDEF"), ("CA-YAP", "IJKLM")):
                for i, serum in enumerate(("absent", "present")):
                    if cols[0] not in values:
                        continue
                    d1, p27 = (values.get(cols[j + i]) for j in (1, 3))
                    records.append({"density_bin": values[cols[0]], "condition": condition, "serum": serum,
                                    "cyclin_D1_normalized": d1 if d1 != "NaN" else None,
                                    "p27_normalized": p27 if p27 != "NaN" else None})
    write_rows(output / "matched-density.csv", records)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", choices=("fan", "upadhya", "ferrick"))
    parser.add_argument("source", type=Path, help="Extracted sample_data/Data, A008_data.mat or Ferrick source workbook")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    print({"fan": fan, "upadhya": upadhya, "ferrick": ferrick}[args.reference](args.source, args.output))


if __name__ == "__main__":
    main()
