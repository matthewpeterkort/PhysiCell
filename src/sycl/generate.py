"""Lower PhysiCell's CUDA launch syntax into a disposable SYCL build tree."""

import re
import sys
from pathlib import Path

# Launch arguments must be evaluated on the host. Only their values can
# cross the device boundary (the owning buffers are not device-copyable).
LAUNCH = re.compile(r"(\w+(?:<[^;{}<>]+>)?)<<<([^<>;]+)>>>\s*\(")
VENDOR_HEADER = re.compile(r"^#include <(?:cuda/|cub/|thrust/)[^>]+>", re.MULTILINE)


def launch(match):
    kernel, configuration = match.groups()
    grid, block, *extra = configuration.split(",")
    stream = "nullptr"
    if extra:
        if len(extra) != 2 or extra[0].strip() != "0":
            # Dynamic shared-memory launches occur in CUDA-only branches.
            # Let the compiler reject any that survive preprocessing.
            return match.group()
        stream = extra[1].strip()
    return (f"intel_gpu::launch({grid}, {block.strip()}, {stream}, "
            f"[](auto... values) {{ {kernel}(values...); }}, ")


def translate(source):
    text = source.read_text()
    text = VENDOR_HEADER.sub('#include "sycl/algorithms.h"', text)
    text = text.replace("#include <cuda_runtime.h>", '#include "sycl/runtime.h"')
    text = text.replace("#include <cuda.h>", '#include "sycl/memory.h"')
    text = text.replace("__CUDACC__", "PHYSICELL_SYCL")
    text = re.sub(r"\b(?:__global__|__host__|__device__)\b", "", text)
    text = re.sub(r"\b(blockIdx|blockDim|threadIdx)\.([xy])\b",
                  lambda m: f"intel_gpu::{m[1]}_{m[2]}()", text)
    text = text.replace("cuda::std::bit_cast", "std::bit_cast")
    text = text.replace("cub::", "intel_gpu::").replace("thrust::", "intel_gpu::")
    text = LAUNCH.sub(launch, text)
    return text


def generate(root):
    for folder in ("src/cuda", "tests/cuda", "extensions"):
        for source in Path(folder).rglob("*"):
            if source.suffix not in (".cu", ".cuh", ".h"):
                continue
            target = root / source
            target.parent.mkdir(parents=True, exist_ok=True)
            content = translate(source)
            if not target.exists() or target.read_text() != content:
                target.write_text(content)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
