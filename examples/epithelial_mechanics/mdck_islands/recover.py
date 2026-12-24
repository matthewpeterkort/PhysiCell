"""Verify staged case and ARC archive hashes before analyzing a batch."""

import argparse
import json
import tarfile
from pathlib import Path

from archive import digest
from physicell.runner import _read_result


def hashes(path):
    return {Path(name).name: sha for sha, name in (s.split(maxsplit=1) for s in path.read_text().splitlines())}


def recover(cache, batch):
    folder = cache / batch
    original = cache / "inputs" / batch / "manifest.json"
    if original.read_bytes() != (folder / "manifest.json").read_bytes():
        raise ValueError("Mismatched staged cases")
    cases = json.loads(original.read_text())["cases"]
    files = hashes(folder / "hashes.txt")
    archives = hashes(folder / "archives.sha256")
    binaries = [sha for name, sha in files.items() if not name.endswith(".yaml")]
    if len(binaries) != 1 or len(binaries[0]) != 64:
        raise ValueError("Expected one executable hash")
    print((folder / "device.csv").read_text().strip(), binaries[0])
    for name, spec in cases.items():
        archive = folder / f"{name}.tar"
        model = original.with_name(f"{name}.yaml")
        if not files[model.name] == digest(model) == spec["sha256"] or digest(archive) != archives[archive.name]:
            raise ValueError(f"Hash mismatch: {name}")
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter="data")
        result = _read_result(folder / name, None)
        print(name, result.simulation_time, result.cell_count, f"{result.simulation_wall_seconds:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    args = parser.parse_args()
    recover(args.cache, args.batch)
