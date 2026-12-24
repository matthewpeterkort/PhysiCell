"""Reconstruct stress from saved sheet forces on ARC using only the measured sampling grids."""

import argparse
import json
import os
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path

import numpy as np
import yaml
from archive import ARMS, digest, read_yaml
from fields import forces, sample_mask, stresses
from measure import grid_support, read_frames, read_grid
from recover import hashes
from stress import infer_many
from traction import remaining_poles, substrate_resultant, traction_field


def export_grids(cache, output, validation=False):
    cfg = read_yaml("comparison.yaml")
    output.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        for path in sorted((cache / "data" / arm).glob("island*")):
            _, _, _, masks = grid_support(path, cfg)
            x, y, data = read_grid(path, "traction", cfg)
            keep = np.stack([sample_mask(mask, x, y) for mask in masks])
            extra = {}
            if validation:
                extra["measured"] = np.moveaxis(data["tx"] + 1j * data["ty"], -1, 0)
            np.savez_compressed(output / f"{arm}-{path.name}.npz", masks=keep, x=x, y=y, **extra)


def case_fields(name, batch, runs, input_hashes, cfg, diagnostic, x, y):
    source = runs / f"{name}.tar"
    if digest(source) != input_hashes[source.name]:
        raise ValueError(f"Invalid archive {source}")
    case = json.loads((batch / "manifest.json").read_text())["cases"][name]
    path = batch / f"{name}.yaml"
    if digest(path) != case["sha256"]:
        raise ValueError(f"Invalid model {path}")
    config = yaml.load(path.read_text(), Loader=yaml.CSafeLoader)
    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(source) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                target = Path(temp) / member.name
                if target.parent != Path(temp) / name or member.name.startswith("/"):
                    raise ValueError("Unexpected result path")
                target.parent.mkdir(exist_ok=True)
                with target.open("wb") as file:
                    file.write(tar.extractfile(member).read())
        for frame in read_frames(Path(temp) / name, cfg):
            position = frame.cell_column("position")[:, :2].astype(float)
            radius = np.sqrt(frame.cell_column("plate_area_um2").astype(float) / np.pi)
            elastic = frame.cell_column("sheet_elastic_force_pN").astype(float)
            if np.any(frame.cell_column("sheet_area_um2") <= 0):
                raise ValueError(f"Sheet lost cells at {frame.simulation_time}")
            force = substrate_resultant(position, radius, elastic, config, frame)
            audit = {}
            if diagnostic:
                fields = {}
                for mode in diagnostic:
                    poles, pulls = remaining_poles(frame, position, config, cfg, mode)
                    audit[mode] = {"pole_load_pN": np.linalg.norm(pulls, axis=1).sum()}
                    fields[mode] = traction_field(np.vstack([position, poles]), np.vstack([force, pulls]), x, y, cfg,
                                                  audit=audit[mode])
            else:
                fields = {"resultant": traction_field(position, force, x, y, cfg)}
            yield fields, audit


def solve(name, batch, runs, grids, input_hashes, cfg, diagnostic):
    case = json.loads((batch / "manifest.json").read_text())["cases"][name]
    with np.load(grids / f"{case['arm']}-{case['island']}.npz") as data:
        masks, x, y = data["masks"], data["x"], data["y"]
        validate = diagnostic and case["seed"] == cfg["seeds"][0]
        measured = data["measured"] if validate else None
    rows = {}
    stream = case_fields(name, batch, runs, input_hashes, cfg, diagnostic, x, y)
    for k, (mask, (fields, audit)) in enumerate(zip(masks, stream, strict=True)):
        if validate:
            fields["measured"] = measured[k]
        tensors = infer_many(mask, list(fields.values()), cfg)
        for (mode, field), tensor in zip(fields.items(), tensors, strict=True):
            values = stresses(*tensor, x, y, mask, cfg)
            if diagnostic:
                values.update(forces(field, x, y, mask, cfg))
            if mode in audit:
                values.update(audit[mode])
            rows.setdefault(mode, []).append({key: np.asarray(value).tolist() for key, value in values.items()})
    results = {mode: {key: [row[key] for row in series] for key in series[0]} for mode, series in rows.items()}
    return results if diagnostic else results["resultant"]


def solve_group(island, cases, grids, output, cfg):
    """One finite-element factorization per island and frame, shared across simulations."""
    with np.load(grids / f"{island}.npz") as data:
        masks, x, y = data["masks"], data["x"], data["y"]
    results = {path: {} for path in cases}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(closing(case_fields(*case, cfg, False, x, y)))
            for case in cases.values()
        ]
        for mask, *rows in zip(masks, *streams, strict=True):
            tensors = infer_many(mask, [fields["resultant"] for fields, _ in rows], cfg)
            for result, tensor in zip(results.values(), tensors, strict=True):
                for key, value in stresses(*tensor, x, y, mask, cfg).items():
                    result.setdefault(key, []).append(value.tolist())
    for path, result in results.items():
        (output / path).write_text(json.dumps(result, allow_nan=False))
    return island, len(results)


def reconstruct_groups(cohorts, grids, output):
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    groups = {}
    for batch, runs in cohorts:
        manifest = (batch / "manifest.json").read_bytes()
        if manifest != (runs / "manifest.json").read_bytes():
            raise ValueError(f"Run manifest does not match {batch}")
        input_hashes = hashes(runs / "archives.sha256")
        (output / batch.name).mkdir(parents=True, exist_ok=False)
        for name, meta in json.loads(manifest)["cases"].items():
            key = f"{meta['arm']}-{meta['island']}"
            path = Path(batch.name) / f"{name}.json"
            groups.setdefault(key, {})[path] = (name, batch, runs, input_hashes)
    with ProcessPoolExecutor(int(os.environ["SLURM_CPUS_PER_TASK"])) as pool:
        tasks = [pool.submit(solve_group, key, cases, grids, output, cfg) for key, cases in groups.items()]
        for task in tasks:
            island, count = task.result()
            print("Scored", island, count, flush=True)


def reconstruct(batch, runs, grids, output, diagnostic, island=None, previous=None):
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    if (batch / "manifest.json").read_bytes() != (runs / "manifest.json").read_bytes():
        raise ValueError("Run manifest does not match")
    cases = json.loads((batch / "manifest.json").read_text())["cases"]
    if island:
        cases = {name: c for name, c in cases.items() if f"{c['arm']}-{c['island']}" == island}
        if not cases:
            raise ValueError("Island missing from run manifest")
    if previous:
        cases = {name: c for name, c in cases.items() if not (previous / f"{name}.json").exists()}
    solver = partial(solve, batch=batch, runs=runs, grids=grids, input_hashes=hashes(runs / "archives.sha256"),
                     cfg=cfg, diagnostic=diagnostic)
    output.mkdir(exist_ok=True, parents=True)
    failures = []
    with ProcessPoolExecutor(int(os.environ["SLURM_CPUS_PER_TASK"])) as pool:
        jobs = {name: pool.submit(solver, name) for name in cases}
        for name, job in jobs.items():
            try:
                result = job.result()
                (output / f"{name}.json").write_text(json.dumps(result, allow_nan=False))
                print("Scored", name, flush=True)
            except ValueError as exc:
                print("FAILED", name, exc, flush=True)
                failures.append(name)
    if failures:
        raise ValueError(f"Open stress cases: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--export-grids", type=Path, metavar="CACHE")
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--also", action="append", nargs=2, type=Path, metavar=("BATCH", "RUNS"))
    parser.add_argument("--grids", type=Path)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--isolated-control", action="store_true")
    parser.add_argument("--island", help="Repeat a complete island including every seed")
    parser.add_argument("--previous", type=Path, help="Skip cases already present in this verified partial run")
    args = parser.parse_args()
    if args.export_grids:
        export_grids(args.export_grids, args.output, args.diagnostic)
    elif args.also:
        if args.diagnostic or args.island or args.previous:
            parser.error("Grouped analysis requires complete primary cohorts")
        reconstruct_groups([(args.batch, args.runs), *args.also], args.grids, args.output)
    else:
        modes = ["ring", "polar"] if args.diagnostic else []
        if args.isolated_control:
            if not modes:
                parser.error("--isolated-control requires --diagnostic")
            modes.extend(["isolated_ring", "isolated_polar"])
        reconstruct(args.batch, args.runs, args.grids, args.output, modes, args.island, args.previous)
