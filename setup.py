"""Build the optional CUDA extension with the simulator's Makefile."""

import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildCudaExtension(build_ext):
    def build_extension(self, ext):
        if sys.platform != "linux":
            raise RuntimeError("The PhysiCell CUDA extension requires Linux.")

        root = Path(__file__).resolve().parent
        objects = (Path(self.build_temp) / "physicell-cuda").resolve()
        output = Path(self.get_ext_fullpath(ext.name))
        output.parent.mkdir(parents=True, exist_ok=True)
        include = sysconfig.get_path("include")
        platform_include = sysconfig.get_path("platinclude")
        includes = " ".join(f"-I{shlex.quote(path)}" for path in dict.fromkeys((include, platform_include)))
        nvcc_flags = os.environ.get("NVCC_FLAGS", "-O3 -std=c++20 -arch=sm_75")
        cxx_flags = os.environ.get("CXXFLAGS", "-O3 -std=c++20")
        subprocess.run(
            [
                os.environ.get("MAKE", "make"),
                *([f"-j{self.parallel}"] if self.parallel else []),
                "python-extension",
                f"BUILD={objects}",
                f"PYTHON_CFLAGS={includes} -DPy_LIMITED_API=0x030A0000",
                f"CXXFLAGS={cxx_flags} -fPIC",
                f"NVCC_FLAGS={nvcc_flags} -Xcompiler=-fPIC",
            ],
            cwd=root,
            check=True,
        )
        shutil.copyfile(objects / "_native.so", output)


build_cuda = os.environ.get("PHYSICELL_BUILD_CUDA") == "1"

setup(
    ext_modules=[Extension("physicell._native", sources=[], py_limited_api=True)] if build_cuda else [],
    cmdclass={"build_ext": BuildCudaExtension},
    options={"bdist_wheel": {"py_limited_api": "cp310"}} if build_cuda else {},
)
