"""Build one backend wheel from the PhysiCell source checkout."""

import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[3]
with (ROOT / "pyproject.toml").open("rb") as metadata:
    version = tomllib.load(metadata)["project"]["version"]

backend = os.environ.get("PHYSICELL_BACKEND", "cuda")
if backend not in {"cuda", "xpu"}:
    raise ValueError("PHYSICELL_BACKEND must be cuda or xpu when building a native wheel")


class BuildGpuExtension(build_ext):
    def build_extension(self, ext):
        if sys.platform != "linux":
            raise RuntimeError("The PhysiCell GPU extension requires Linux.")

        objects = (Path(self.build_temp) / f"physicell-{backend}").resolve()
        output = Path(self.get_ext_fullpath(ext.name))
        output.parent.mkdir(parents=True, exist_ok=True)
        prebuilt = os.environ.get("PHYSICELL_PREBUILT_EXTENSION")
        if prebuilt:
            shutil.copyfile(Path(prebuilt).resolve(strict=True), output)
            return

        include = sysconfig.get_path("include")
        platform_include = sysconfig.get_path("platinclude")
        includes = " ".join(f"-I{shlex.quote(path)}" for path in dict.fromkeys((include, platform_include)))
        nvcc_flags = os.environ.get("NVCC_FLAGS", "-O3 -std=c++20 -arch=sm_75")
        sycl_flags = os.environ.get("SYCL_FLAGS", "-O3 -std=c++20 -fsycl -ffp-contract=off -fno-reciprocal-math")
        cxx_flags = os.environ.get("CXXFLAGS", "-O3 -std=c++20")
        subprocess.run(
            [
                os.environ.get("MAKE", "make"),
                *([f"-j{self.parallel}"] if self.parallel else []),
                "python-extension",
                "BACKEND=sycl" if backend == "xpu" else "BACKEND=cuda",
                f"BUILD={objects}",
                f"PYTHON_CFLAGS={includes} -DPy_LIMITED_API=0x030A0000",
                f"CXXFLAGS={cxx_flags} -fPIC",
                f"NVCC_FLAGS={nvcc_flags} -Xcompiler=-fPIC",
                f"SYCL_FLAGS={sycl_flags} -fPIC",
            ],
            cwd=ROOT,
            check=True,
        )
        shutil.copyfile(objects / "_native.so", output)


setup(
    name=f"physicell-{backend}",
    version=version,
    description=f"Native {backend.upper()} backend for PhysiCell GPU",
    long_description=(ROOT / "src/python" / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    install_requires=[f"physicell=={version}"] + (["intel-sycl-rt==2026.3.0"] if backend == "xpu" else []),
    packages=[],
    ext_modules=[Extension(f"physicell_{backend}._native", sources=[], py_limited_api=True)],
    cmdclass={"build_ext": BuildGpuExtension},
    options={
        "build": {"build_base": str(ROOT / "build" / "wheels" / backend)},
        "bdist_wheel": {"py_limited_api": "cp310"},
    },
)
