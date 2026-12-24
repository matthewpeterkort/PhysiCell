"""Verify S1 evidence, with optional local replay of all stored scores. No simulation."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from archive import ROOT, digest, read_yaml, verify
from compare import arrays, cohort, score


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_table(name):
    with (ROOT / "results" / name).open() as f:
        return list(csv.DictReader(f))


def validate(cache=None):
    metadata = json.loads((ROOT / "results/manifest.json").read_text())
    cfg = read_yaml("comparison.yaml")
    for path, checksum in metadata["frozen"].items():
        require(digest(ROOT / path) == checksum, f"Frozen study file changed: {path}")
    for path, checksum in metadata["analysis_files"].items():
        require(digest(ROOT / path) == checksum, f"Recorded analysis version differs: {path}")
    jobs = {int(row["slurm_job"]): row for row in read_table("allocations.csv")}
    cases = read_table("artifacts.csv")
    summaries = read_table("runs.csv")
    records = {(r["batch"], r["name"]): r for r in summaries if r["batch"] != "reference"}
    require(sum(r["batch"] == "reference" for r in summaries) == 8, "Expected eight independent island records")
    require(len({(r["batch"], r["case"]) for r in cases}) == len(cases), "Duplicated case")
    require({row["batch"] for row in cases} == set(metadata["batches"]), "Unexpected batch inventory")
    if cache is not None:
        for spec in read_yaml("sources.yaml")["files"].values():
            verify(cache / "raw" / spec["name"], spec)
        for path, checksum in metadata["source_bundles"].items():
            require(digest(cache/path) == checksum, f"Versioned source archive differs: {path}")
    for batch, run in metadata["batches"].items():
        job = jobs[run["job"]]
        require(job["state"] == "COMPLETED" and job["exit"] == "0:0" and job["allocated_gpus"] == "1"
                and job["batch"] == batch and job["partition"] == "gpu", f"Invalid GPU record for {batch}")
        selection = [c for c in cases if c["batch"] == batch]
        require(len(selection) == run["cases"], f"Missing GPU cases in {batch}")
        if cache is not None:
            for folder in (cache / batch, cache / "inputs" / batch):
                require(digest(folder / "manifest.json") == run["manifest_sha256"], f"Changed manifest for {folder}")
            cli = (cache / batch / "hashes.txt").read_text().split()[0]
            require(cli == run["engine_sha256"], f"Engine mismatch for {batch}")
        for item in selection:
            name = item["case"]
            require(int(item["job"]) == run["job"], f"Unmatched job for {batch}/{name}")
            if run["analysis_directory"] != "step":
                row = records.pop((batch, name))
                require(row["model_sha256"] == item["model_sha256"] and row["engine_sha256"] == run["engine_sha256"],
                        f"Input or executable mismatch for {batch}/{name}")
            if cache is not None:
                model = cache / "inputs" / batch / f"{name}.yaml"
                tar = cache / batch / f"{name}.tar"
                require(digest(model) == item["model_sha256"] and digest(tar) == item["result_sha256"],
                        f"Hash mismatch for {batch}/{name}")
    require(not records, "Unexpected case in run summary")
    checks = 0
    for path in sorted((ROOT/"results").glob("*-scores.csv")):
        batch = path.name.removesuffix("-scores.csv")
        saved = read_table(path.name)
        expected = [(key, arm) for family in cfg["metrics"].values() for key in family
                    for arm in ("low", "high", "contrast")]
        require([(row["metric"], row["arm"]) for row in saved] == expected, f"Incomplete score table: {batch}")
        if cache is not None:
            stress = metadata["batches"][batch]["analysis_directory"] or None
            measured, modeled = cohort(cache, batch, cfg, stress)
            results = [item for family in cfg["metrics"].values() for key in family
                       for item in score(*arrays(measured, modeled, key))]
            for item, row in zip(results, saved, strict=True):
                require(item["status"] == row["status"], f"Changed verdict for {batch} {row['metric']} {row['arm']}")
                for k in ("predicted", "observed", "rmse", "limit"):
                    np.testing.assert_allclose(item[k], float(row[k]), rtol=1e-10, atol=1e-10, equal_nan=True)
        checks += len(saved)
    print(f"{len(metadata['batches'])} GPU batches, {len(cases)} trajectories, {checks} score records")
    print("Final S1 verdicts", dict(Counter(row["status"] for row in read_table("dragarea-scores.csv"))))
    print("Cache and numerical scores verified" if cache else "Index verified without the local cache")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", nargs="?", type=Path)
    validate(parser.parse_args().cache)
