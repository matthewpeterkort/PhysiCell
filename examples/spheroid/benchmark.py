"""Time one engine per Linux allocation on a shared spheroid definition."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import yaml

from experiment import (
    SCALE_CORE_RADIUS_UM,
    binary_hash,
    generate_lattice_csv,
    prepare_model,
    read_cpu_snapshot,
    summarize_frame,
    write_reference,
)
from physicell import Snapshot


def prepare(root, args):
    root.mkdir(parents=True)
    cells = root / "cells.csv"
    radius = generate_lattice_csv(cells, args.population)
    model = prepare_model(
        root, seed=args.seed, extended=True, rule_driven=True, initial_cell_file=cells,
        duration_minutes=args.minutes, snapshot_interval_minutes=args.interval,
        starting_radius_um=radius, summary_only=True,
    )
    model["save"]["full_data"]["enable"] = args.snapshots
    (root / "model.yaml").write_text(yaml.safe_dump(model, sort_keys=False))
    if args.engine == "cpu":
        write_reference(model, root / "cpu-reference.xml", root / "output", args.threads)
    return {
        "seed": args.seed,
        "initial_cells": args.population,
        "input_sha256": binary_hash(cells),
        "radius_um": radius,
        "half_extent_um": model["domain"]["x_max"],
        "max_minutes": args.minutes,
        "snapshot_interval_minutes": args.interval if args.snapshots else None,
        "diffusion_minutes": model["overall"]["dt_diffusion"],
    }


def run_engine(root, args):
    output = root / "output"
    output.mkdir()
    env = os.environ.copy()
    if args.engine == "cpu":
        env.update(OMP_NUM_THREADS=str(args.threads), OMP_PLACES="cores",
                   OMP_PROC_BIND="spread", OMP_WAIT_POLICY="PASSIVE")
        command = [args.executable, root / "cpu-reference.xml"]
    else:
        env.update(PHYSICELL_GPU_CELL_CAPACITY=str(args.capacity), PHYSICELL_REPORT_PHASE_TIMES="1",
                   BIOFVM_REPORT_TRANSFERS="1")
        command = [args.executable, root / "model.yaml", "--run-dir", output]
        if args.gpus:
            command += ["--gpus", str(args.gpus)]
        if args.host_columns:
            command += ["--host-columns", "on"]
        if args.host_volume_slots:
            command += ["--host-volume-slots", str(args.host_volume_slots)]
        if args.snapshot_format:
            command += ["--snapshot-format", args.snapshot_format]
        if not args.snapshots:
            command += ["--snapshots", "off"]

    log = root / "run.log"
    with log.open("wb") as stream:
        start = time.monotonic()
        with subprocess.Popen(command, cwd=root, env=env, stdout=stream,
                              stderr=subprocess.STDOUT) as process:
            _, status, usage = os.wait4(process.pid, 0)
            wall = time.monotonic() - start
            process.returncode = os.waitstatus_to_exitcode(status)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command, stderr=log)

    text = log.read_text(errors="replace")
    result = re.search(r"Simulated [\d.e+-]+ min with (\d+) cells", text)
    loop = re.search(r"Simulation wall time: ([\d.e+-]+)", text)
    if not result or not loop:
        raise RuntimeError(f"Missing final simulation summary in {log}")

    files = sorted(path for path in output.iterdir() if path.is_file())
    flush = 0.0
    if args.snapshots:
        start = time.monotonic()
        for path in [*files, output]:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        flush = time.monotonic() - start
    return {
        "engine": args.engine,
        "executable_sha256": binary_hash(args.executable),
        "cpu_threads": args.threads if args.engine == "cpu" else None,
        "gpu_slots": args.capacity if args.engine == "cuda" else None,
        "gpus": (args.gpus or int(env.get("PHYSICELL_GPU_COUNT", "1"))) if args.engine == "cuda" else None,
        "host_volume_slots": args.host_volume_slots if args.engine == "cuda" else None,
        "host_columns": args.host_columns if args.engine == "cuda" else None,
        "snapshot_format": (
            ("upstream" if args.engine == "cpu" else args.snapshot_format or "compact")
            if args.snapshots else None
        ),
        "final_cells": int(result[1]),
        "loop_s": float(loop[1]),
        "process_s": wall,
        "fsync_s": flush,
        "process_plus_fsync_s": wall + flush,
        "user_s": usage.ru_utime,
        "system_s": usage.ru_stime,
        "peak_rss_kib": usage.ru_maxrss // 1024 if sys.platform == "darwin" else usage.ru_maxrss,
        "input_blocks": usage.ru_inblock,
        "output_blocks": usage.ru_oublock,
        "output_bytes": sum(path.stat().st_size for path in files),
    }


def measure_frame(path, half_extent):
    if path.suffix == ".xml":
        minutes, cells, fields = read_cpu_snapshot(path)
        xyz, dead, nutrient = cells["position"], cells["dead"], fields[:, 4]
        engine = "cpu"
    else:
        snapshot = Snapshot(path)
        minutes = snapshot.simulation_time
        xyz, dead = snapshot.cell_column("position"), snapshot.cell_column("dead")
        nutrient = snapshot.substrate("nutrient")
        engine = "cuda"
    if not np.isfinite(xyz).all() or not np.isfinite(nutrient).all() or not np.isin(dead, [0, 1]).all():
        raise ValueError(f"Invalid position, death flag or nutrient in {path}")
    frame = summarize_frame(engine, xyz, dead, nutrient, SCALE_CORE_RADIUS_UM)
    extent = np.abs(xyz).max(axis=1, initial=0.)
    frame.update(name=path.stem, time_min=minutes, max_abs_um=float(extent.max(initial=0.)),
                 near_wall_10um=int((extent >= half_extent - 10).sum()))
    return frame


def read_frames(output, report):
    suffix = ".xml" if report["engine"] == "cpu" else ".json"
    names = ["initial", *(p.stem for p in sorted(output.glob(f"output*{suffix}"))), "final"]
    frames = [measure_frame(output / (name + suffix), report["half_extent_um"]) for name in names]
    interval = report["snapshot_interval_minutes"]
    dt = report["diffusion_minutes"]
    end = (math.floor(report["max_minutes"] / dt) + 1) * dt
    schedule = [0., *(i * interval for i in range(1, math.floor(end / interval) + 1)), end]
    np.testing.assert_allclose([f["time_min"] for f in frames], schedule, rtol=0, atol=1e-9)
    for frame, key in [(frames[0], "initial_cells"), (frames[-1], "final_cells")]:
        if frame["live_count"] + frame["dead_count"] != report[key]:
            raise ValueError(f"Population mismatch at {frame['name']}")
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("cpu", "cuda"))
    parser.add_argument("directory", type=Path, help="New directory on the benchmark filesystem")
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--population", type=int, default=1_000_000)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--host-volume-slots", type=int, default=0)
    parser.add_argument("--host-columns", action="store_true")
    parser.add_argument("--threads", type=int, default=46)
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--minutes", type=float, default=1440.)
    parser.add_argument("--interval", type=float, default=60.)
    parser.add_argument("--snapshots", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--snapshot-format", choices=("compact", "legacy"),
                        help="CUDA only. Select the on-disk representation for the output control.")
    args = parser.parse_args()
    if args.capacity is None:
        args.capacity = 2 * args.population
    if args.threads < 1 or args.population < 1 or args.capacity < args.population:
        parser.error("Use positive thread and cell counts and enough capacity for the initial population")
    if args.engine != "cuda" and (args.gpus is not None or args.host_volume_slots or args.host_columns):
        parser.error("GPU memory and device options require the CUDA engine")
    if args.gpus is not None and args.gpus < 1:
        parser.error("Use at least one GPU")
    if not 0 <= args.host_volume_slots <= args.capacity:
        parser.error("Choose a host volume slot count from zero to the reserved capacity")
    if args.snapshot_format and (args.engine != "cuda" or not args.snapshots):
        parser.error("--snapshot-format requires a CUDA run with snapshots enabled")
    if any(not math.isfinite(t) or t <= 0 or not (t * 8).is_integer() for t in (args.minutes, args.interval)):
        parser.error("The duration and snapshot interval must be positive multiples of 0.125 minutes")
    if not args.prepare_only:
        if not args.executable:
            parser.error("Pass --executable or --prepare-only")
        args.executable = args.executable.resolve(strict=True)
    root = args.directory.resolve()
    report = prepare(root, args)
    if not args.prepare_only:
        report.update(run_engine(root, args))
        if args.snapshots:
            report["frames"] = read_frames(root / "output", report)
    (root / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "frames"}))


if __name__ == "__main__":
    main()
