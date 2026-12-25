"""Keep simulation code portable and the GPU runtime independent of the model."""

import re
from pathlib import Path

from scripts.cpp_lint import SUFFIXES

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src/core"
GPU = SRC / "gpu"
BACKENDS = (GPU / "cuda", GPU / "sycl")
PORTABLE_SOURCE = (SRC / "simulation", ROOT / "tests/cpp/components")

INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[">]')
VENDOR = re.compile(
    r"\b(?:__CUDA_ARCH__|__CUDACC__|__SYCL_DEVICE_ONLY__|__HIP_DEVICE_COMPILE__|"
    r"KOKKOS_ENABLE_(?:CUDA|SYCL|HIP)|PHYSICELL_EXPECT_\w+)\b"
    r"|\b(?:__global__|__device__|__host__|threadIdx|blockIdx|blockDim|gridDim|__syncwarp|__syncthreads)\b"
    r"|\b(?:cuda|thrust|cub|sycl|oneapi|hip)::"
    r"|\b(?:(?:cu|cuda|hip)[A-Z]\w*|cuda_stream|sycl_queue|hip_stream)\s*\("
)
SDK = re.compile(r"^(?:cuda(?:/|[_.])|thrust/|cub/|sycl/|oneapi/|hip/|rocprim/)")


def project_header(source, name):
    for directory in (source.parent, SRC, ROOT):
        candidate = (directory / name).resolve()
        if candidate.is_file():
            return candidate
    return None


def test_gpu_boundaries():
    violations = []
    for directory in (GPU, *PORTABLE_SOURCE):
        for path in sorted(directory.rglob("*")):
            if path.suffix not in SUFFIXES:
                continue
            for number, line in enumerate(path.read_text().splitlines(), 1):
                location = f"{path.relative_to(ROOT)}:{number}"
                include = INCLUDE.match(line)
                if include:
                    name = include[1]
                    target = project_header(path, name)
                    if directory == GPU:
                        if target and not target.is_relative_to(GPU):
                            violations.append(f"{location}: PC501 GPU runtime depends on {name}\nFix: Pass the data into the GPU runtime from simulation code.")
                    elif SDK.match(name) or (target and any(target.is_relative_to(b) for b in BACKENDS)):
                        violations.append(f"{location}: PC501 backend-specific include {name}\nFix: Move this include to src/core/gpu and use the portable GPU interface.")
                elif directory != GPU and (match := VENDOR.search(line.partition("//")[0])):
                    violations.append(f"{location}: PC501 backend-specific operation {match[0]}\nFix: Use Kokkos or move the operation to src/core/gpu.")
    assert not violations, "\n".join(violations)
