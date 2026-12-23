"""Measure retained Python model memory for a fixed study sweep, excluding native execution."""

import argparse
import gc
import hashlib
import json
import os
import tracemalloc
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from physicell.study import WellStudy


def measure(study, retain):
    gc.collect()
    tracemalloc.start()
    start = perf_counter()
    count = 0
    digest = hashlib.sha256()
    cases = list(study.resolve()) if retain else study.resolve()
    for case in cases:
        digest.update(json.dumps(case.model.settings, sort_keys=True, allow_nan=False, default=os.fspath).encode())
        count += 1
    elapsed = perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dict(cases=count, peak_bytes=peak, seconds=elapsed, sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--seeds", type=int, required=True)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("A positive number of simulation seeds is required")
    study = replace(WellStudy.from_yaml(args.study), seeds=tuple(range(1, args.seeds + 1)))
    if study.protocol.replicate_inputs:
        parser.error("Use a study without separate replicate seed overrides")
    streamed = measure(study, False)
    retained = measure(study, True)
    assert retained["sha256"] == streamed["sha256"] and retained["cases"] == streamed["cases"]
    print(json.dumps(dict(streamed=streamed, retained=retained), indent=2))


if __name__ == "__main__":
    main()
