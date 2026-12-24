"""Write compact evidence tables for reviewing the ARC runs without large archives."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from archive import ARMS, read_yaml
from recover import hashes


def table(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(cache, output, batches):
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    rows = []
    audit = []
    cfg = read_yaml("comparison.yaml")
    for specification in batches:
        batch, _, stress = specification.partition(":")
        reference = batch == "reference"
        if reference:
            cases = {f"{arm}-island{i:02d}": dict(arm=arm, island=f"island{i:02d}", seed="", control="measurement")
                     for arm in ARMS for i in range(1, 5)}
            engine = ""
            base = ""
        else:
            spec = json.loads((cache / batch / "manifest.json").read_text())
            cases = spec["cases"]
            output_dir = cache / batch
            engine = (output_dir / "hashes.txt").read_text().split()[0]
            archives = hashes(output_dir / "archives.sha256")
            job, = {Path(row.split(maxsplit=1)[1]).parent.name
                    for row in (output_dir / "archives.sha256").read_text().splitlines()}
            memory = {}
            if (output_dir / "memory.csv").is_file():
                for record in csv.DictReader((output_dir / "memory.csv").read_text().splitlines()):
                    key = record["case"]
                    memory[key] = max(memory.get(key, 0), int(record["sampled_device_memory_mib"]))
            base = spec.get("base", "baseline")
        for name, case in cases.items():
            meta = dict(batch=batch, name=name, arm=case["arm"], island=case["island"], seed=case["seed"],
                        base=base, control=case["control"])
            result = dict(**meta, model_sha256=case.get("sha256", ""), engine_sha256=engine)
            if not reference:
                run = json.loads((cache / batch / name / "run.json").read_text())
                audit.append(dict(batch=batch, job=job, case=name, seed=case["seed"], prominence=case["prominence"],
                                  start_cells=case["count"], model_sha256=case["sha256"], cells_sha256=case["cell_hash"],
                                  result_sha256=archives[f"{name}.tar"], terminal_min=run["simulation_time"],
                                  simulation_seconds=run["simulation_wall_seconds"], sampled_device_mib=memory.get(name, "")))
                if stress == "step":
                    continue
            folder = cache / "metrics" / batch
            if (folder / f"{name}.failed").exists():
                result["status"] = (folder / f"{name}.failed").read_text().split(" at ")[0]
                summary.append(result)
                continue
            with np.load(folder / f"{name}.npz") as f:
                values = dict(f)
            if stress:
                values.update({k: np.asarray(v) for k, v in json.loads(
                    (cache / stress / f"{name}.json").read_text()).items()})
            result.update(status="measured" if reference else "scored",
                          count_start=int(values["count"][0]), count_end=int(values["count"][-1]),
                          area_start_um2=values["area_um2"][0], area_end_um2=values["area_um2"][-1],
                          min_valid_fraction=np.min(values["valid_motion_fraction"]))
            for key in ("outside_pattern_fraction", "uncoated_area_fraction", "attached_fraction",
                        "mean_scalar_load_pN", "boundary_shift_um", "mean_shape_index", "mean_degree"):
                if key in values:
                    result[f"{key}_start"] = values[key][0]
                    result[f"{key}_end"] = values[key][-1]
            if "volume_sum_um3" in values:
                volume = values["volume_sum_um3"]
                result["max_relative_volume_change"] = np.max(abs(volume/volume[0]-1))
            if "force_imbalance" in values:
                result["max_relative_elastic_imbalance"] = values["force_imbalance"].max()
            for k in range(cfg["expected_images"]):
                row = dict(**meta, time_min=k*cfg["interval_min"])
                for family in cfg["metrics"].values():
                    for key in family:
                        if key in values and k < len(values[key]):
                            a = np.atleast_1d(values[key][k])
                            if len(a) == 1:
                                row[key] = a[0]
                            else:
                                row.update({f"{key}_bin{i}": v for i, v in enumerate(a)})
                rows.append(row)
            for key in ("speed_rms_um_min", "traction_rms_pa", "mean_normal_pa", "max_shear_pa"):
                if key in values:
                    result[key] = values[key].mean()
            result["correlation_25_50"] = values["velocity_correlation"][:, 1].mean()
            if "radial_traction_pa" in values:
                result["edge_pa"] = values["radial_traction_pa"][:, -1].mean()
            summary.append(result)
    table(output / "runs.csv", summary)
    table(output / "artifacts.csv", sorted(audit, key=lambda item: int(item["job"])))
    table(output / "profiles.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("batches", nargs="+", help="BATCH[:STRESS_DIRECTORY] or BATCH:step for one-step checks")
    args = parser.parse_args()
    report(args.cache, args.output, args.batches)
