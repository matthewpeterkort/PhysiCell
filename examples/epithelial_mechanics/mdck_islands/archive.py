"""Check the authors' Figshare files and extract only the S1 measurements."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parent
ARMS = ("low", "high")


def read_yaml(name):
    return yaml.safe_load((ROOT / name).read_text())


def digest(path, algorithm="sha256"):
    checksum = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def verify(destination, spec):
    if destination.stat().st_size != spec["bytes"] or digest(destination, "md5") != spec["md5"]:
        raise ValueError(f"Incorrect length or checksum for {destination}")


def acquire(raw, spec, download):
    destination = raw / spec["name"]
    if download and not destination.exists():
        part = destination.with_suffix(".part")
        subprocess.run([
            "curl", "--fail", "--location", "--retry", "3", "--continue-at", "-", "--output", str(part),
            f"https://ndownloader.figshare.com/files/{spec['file_id']}",
        ], check=True)
        verify(part, spec)
        part.replace(destination)
    else:
        verify(destination, spec)
    return destination


def unpack(archive, output):
    with ZipFile(archive) as z:
        directories = sorted({Path(n).parent for n in z.namelist() if n.endswith("/cell_displacements.mat")})
        expected = [f"island{i:02d}" for i in range(1, 5)]
        if [p.name for p in directories] != expected:
            raise ValueError(f"Unexpected island manifest: {directories}")
        for p in directories:
            target = output / p.name
            target.mkdir(exist_ok=True, parents=True)
            for name in [f"c2_{p.name}.tif", "domain.tif", "cell_displacements.mat",
                         "tract_results.mat", "stress_results.mat"]:
                with z.open(str(p / name)) as src, (target / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=2**20)
            print(target, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    raw = args.cache / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for key, spec in read_yaml("sources.yaml")["files"].items():
        path = acquire(raw, spec, args.download)
        if key in ARMS:
            unpack(path, args.cache / "data" / key)


if __name__ == "__main__":
    main()
