#!/usr/bin/env python3
"""Build the PhysiCell CUDA target inside the ARC sandbox using its Makefile recipes."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


def build_kokkos(flags, workers):
    # Fresh jobs stage the pinned source before entering OpenShell. Derive the
    # compiler and install options from the checkout, including the device arch.
    variables = ("KOKKOS_SRC", "KOKKOS_BUILD", "KOKKOS_PREFIX", "KOKKOS_OPTIONS")
    probe = "".join(f"$(info {key}=$({key}))\n" for key in variables)
    plan = subprocess.check_output(
        ["make", "-n", "-f", "Makefile", "-f", "-", *flags, "arc-query"],
        input=probe + "arc-query: ;\n", text=True,
    )
    values = dict(line.split("=", 1) for line in plan.splitlines() if line.startswith("KOKKOS_"))
    prefix = Path(values["KOKKOS_PREFIX"])
    src = Path(values["KOKKOS_SRC"])
    build = Path(values["KOKKOS_BUILD"])
    installed = (prefix / "lib/libkokkoscore.a", prefix / "lib/libkokkoscontainers.a",
                 prefix / "include/Kokkos_Core.hpp")
    if all(path.is_file() for path in installed):
        return
    if not (src / "CMakeLists.txt").is_file():
        raise RuntimeError("Missing pinned Kokkos source in the sandbox checkout")
    subprocess.run(["cmake", "-G", "Ninja", "-S", src, "-B", build,
                    *shlex.split(values["KOKKOS_OPTIONS"]), "-DCMAKE_INSTALL_LIBDIR=lib"], check=True)
    subprocess.run(["cmake", "--build", build, "--parallel", str(workers), "--target", "install"],
                   check=True)
    if not all(path.is_file() for path in installed):
        raise RuntimeError("Kokkos installation incomplete")
    (build / ".installed").touch()


def main(args):
    if not args or args[-1] not in {"project_gpu", "check-kokkos"}:
        sys.exit("Expected the project_gpu or check-kokkos target")
    workers = len(os.sched_getaffinity(0))
    build_kokkos(args[:-1], workers)
    # Make can describe the dependency graph in this image but cannot spawn
    # recipes. Only compilation steps are independent. Preserve all other order.
    make = ["make", "--no-print-directory", "-n", *args]
    env = os.environ.copy()
    database = subprocess.check_output([*make, "-p"], text=True)
    for key, value in re.findall(r"^(STAMP_\w+|PHYSICELL_BACKEND) := (.*)$", database, re.M):
        env[key] = value
    plan = subprocess.check_output(make, text=True).replace("\\\n", " ")
    pending = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for line in plan.splitlines():
            command = line.strip()
            if not command or command.startswith("make: "):
                continue
            if " -c " in command and " -o " in command and command.endswith(".o"):
                pending.append(pool.submit(subprocess.run, ["/bin/sh", "-ec", command],
                                           env=env, check=True))
                continue
            if not command.startswith("mkdir -p "):
                for task in pending:
                    task.result()
                pending.clear()
            subprocess.run(["/bin/sh", "-ec", command], env=env, check=True)
        for task in pending:
            task.result()


if __name__ == "__main__":
    main(sys.argv[1:])
