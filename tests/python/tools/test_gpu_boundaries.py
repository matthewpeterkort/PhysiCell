"""Keep simulation code portable and the GPU runtime independent of the model."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
GPU = SRC / "gpu"
BACKENDS = (GPU / "cuda", GPU / "sycl")
PORTABLE_SOURCE = (SRC / "simulation", SRC / "extensions", ROOT / "extensions", ROOT / "tests/cpp/components")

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
            if path.suffix not in {".cpp", ".h", ".cu", ".cuh", ".hpp"}:
                continue
            for number, line in enumerate(path.read_text().splitlines(), 1):
                location = f"{path.relative_to(ROOT)}:{number}"
                include = INCLUDE.match(line)
                if include:
                    name = include[1]
                    target = project_header(path, name)
                    if directory == GPU:
                        if target and not target.is_relative_to(GPU):
                            violations.append(f"{location} GPU runtime depends on {name}")
                    elif SDK.match(name) or (target and any(target.is_relative_to(b) for b in BACKENDS)):
                        violations.append(f"{location} vendor include {name} belongs in src/gpu")
                elif directory != GPU and (match := VENDOR.search(line.partition("//")[0])):
                    violations.append(f"{location} vendor operation {match[0]} belongs in src/gpu")
    assert not violations, "\n".join(violations)
