#!/usr/bin/env python3
"""Scale the fixed-population 90M workload within a single CUDA host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests/fixtures/fixed-90m.yaml"


def configure(count, steps, destination, geometry, bin_width):
    model = yaml.safe_load(SOURCE.read_bytes())
    model["options"].update(gpu_mechanics_work=geometry, gpu_mechanics_bin_width=bin_width)
    types = len(model["cell_definitions"])
    if count < types or count % types or count >= 2**32:
        raise ValueError("use a positive multiple of three below 2^32 cells")
    # Keep density as close as possible to the source model on the 30 µm grid.
    edge = max(1, round(156 * (count / 90_000_000) ** (1 / 3))) * 30
    for axis in "xyz":
        model["domain"][axis + "_max"] = edge
    model["user_parameters"]["number_of_cells"]["value"] = count // types
    if steps != 12:
        model["overall"]["max_time"] = (steps - 0.5) * model["overall"]["dt_diffusion"]
    destination.write_text(yaml.safe_dump(model, sort_keys=False))
    return edge


def memory_samples(stream, pid):
    stream.seek(0)
    by_device = {}
    for line in stream:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3 and fields[0] == str(pid) and fields[2].isdigit():
            device, used = fields[1], int(fields[2])
            by_device[device] = max(used, by_device.get(device, 0))
    return sorted(by_device.values())


def measure(model, args, check):
    env = dict(os.environ, PHYSICELL_REPORT_PHASE_TIMES="1")
    env.pop("PHYSICELL_REPORT_STATE", None)
    if check:
        env["PHYSICELL_REPORT_STATE"] = "1"
    command = [str(ROOT / "project_gpu"), str(model), "--gpus", str(args.gpus),
               "--capacity", str(args.cells), "--snapshots", "off"]
    if args.host_volume_slots:
        command.extend(("--host-volume-slots", str(args.host_volume_slots)))
    with tempfile.TemporaryFile(mode="w+") as samples, tempfile.TemporaryFile(mode="w+") as log:
        sampler = subprocess.Popen(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
             "--format=csv,noheader,nounits", "-lms", "100"], stdout=samples)
        try:
            start = time.perf_counter()
            process = subprocess.Popen(command, cwd=ROOT, env=env, text=True,
                                       stdout=subprocess.PIPE if check else log, stderr=subprocess.STDOUT)
            if process.stdout is not None:
                with process.stdout:
                    for line in process.stdout:
                        if line.startswith("Warning: "):
                            print(line, file=sys.stderr, end="", flush=True)
                        log.write(line)
            _, status, usage = os.wait4(process.pid, 0)
            seconds = time.perf_counter() - start
            process.returncode = os.waitstatus_to_exitcode(status)
        finally:
            sampler.terminate()
            sampler.wait()
        log.seek(0)
        text = log.read()
        peaks = memory_samples(samples, process.pid)
    if process.returncode:
        raise RuntimeError(text[-3000:])
    result = re.search(r"Simulated (\S+) min with (\d+) cells", text)
    if not result or int(result[2]) != args.cells or abs(float(result[1]) - args.steps * 0.01) > 1e-5:
        raise RuntimeError("Unexpected population or horizon\n" + text[-1500:])
    blocks = re.findall(r"CUDA device (\d+) blocks (\d+) mapped bytes (\d+)", text)
    if args.gpus > 1 and (len(blocks) != args.gpus or any(int(b) == 0 or int(m) == 0 for _, b, m in blocks)):
        raise RuntimeError("Expected resident data and work on every GPU\n" + text[-1500:])
    record = dict(check=check, process_s=seconds, user_s=usage.ru_utime, system_s=usage.ru_stime,
                  rss_kib=usage.ru_maxrss, loop_s=float(re.search(r"Simulation wall time: (\S+)", text)[1]),
                  final_minutes=float(result[1]), peak_mib=peaks,
                  mapped_bytes_each=int(blocks[0][2]) if blocks else None,
                  dispatched_blocks=[int(b) for _, b, _ in blocks])
    placement = re.search(r"CUDA volumes shared_types (\d+) host_slots (\d+) host_bytes (\d+)", text)
    if not placement or int(placement[2]) != args.host_volume_slots or int(placement[3]) != args.host_volume_slots * 32:
        raise RuntimeError("Unexpected volume placement\n" + text[-1500:])
    record.update(shared_types=int(placement[1]), host_volume_bytes=int(placement[3]))
    slab = re.search(r"CUDA slab movement (\w+) keys (\w+)", text)
    if slab:
        record.update(movement=slab[1], keys=slab[2])
    if len(peaks) != args.gpus:
        raise RuntimeError(f"Missing GPU memory samples, got {peaks}")
    if check:
        observation = re.search(r"CUDA state (.+)", text)
        if not observation:
            raise RuntimeError("State observation is missing")
        state = {key: int(value) for key, value in re.findall(r"(\w+) (\d+)", observation[1])}
        if state["live"] != args.cells or state["dead"] or state["reassigned"] or state["nonfinite"]:
            raise RuntimeError(f"Unexpected final state: {state}")
        if (state["diffusion_steps"], state["mechanics_steps"], state["phenotype_steps"]) != (
                args.steps, (args.steps + 4) // 5, (args.steps + 9) // 10):
            raise RuntimeError(f"Unexpected phase counts: {state}")
        record.update(state)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--cells", type=int, default=90_000_000)
    parser.add_argument("--host-volume-slots", type=int, default=0)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--geometry", choices=("slab", "spatial"), default="spatial")
    parser.add_argument("--bin-width", type=int, choices=(10, 15), default=10)
    args = parser.parse_args()
    if min(args.steps, args.gpus, args.repeats) <= 0:
        parser.error("steps, gpus, and repeats must be positive")
    if not 0 <= args.host_volume_slots <= args.cells:
        parser.error("host-volume-slots must be between zero and the population size")
    with tempfile.TemporaryDirectory(prefix="physicell-scale-") as temporary:
        model = Path(temporary) / "scale.yaml"
        edge = configure(args.cells, args.steps, model, args.geometry, args.bin_width)
        if (edge // args.bin_width) ** 3 >= 2**31:
            parser.error("mechanics index exceeds the signed voxel range, choose wider bins")
        spec = dict(vars(args), edge_um=edge, job=os.environ.get("SLURM_JOB_ID"),
                    config_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
        print("WORKLOAD", json.dumps(spec), flush=True)
        trials = []
        for index in range(args.repeats + 1):
            record = measure(model, args, check=index == 0)
            print("TRIAL", json.dumps(dict(spec, trial=index, **record)), flush=True)
            if record["check"] and record["outside"]:
                raise SystemExit(f"Fixed benchmark failed: cells outside the domain = {record['outside']}. "
                                 "Skipping timed trials.")
            if not record["check"]:
                trials.append(record)
        print("MEDIAN", *(f"{key}={statistics.median(r[key] for r in trials):.6g}"
                          for key in ("loop_s", "process_s")), flush=True)


if __name__ == "__main__":
    main()
