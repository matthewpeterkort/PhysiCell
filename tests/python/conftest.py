"""GPU requirements belong to test selection, never to model configuration."""

import ctypes
import os
import subprocess
import sys
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location

import pytest
from mechanism_cases import CLI, validate_flatbuffer, validate_yaml


def pytest_addoption(parser):
    group = parser.getgroup("physicell")
    group.addoption(
        "--build-dir", default="build/fp64", help="Directory with the matching C++ test executables"
    )
    group.addoption("--require-native", action="store_true", help="Fail on missing native validation inputs")
    group.addoption("--require-gpu", action="store_true", help="Fail if a requested GPU test cannot run")
    group.addoption("--gpus", type=int, default=2, help="Number of peers for multi-GPU tests")
    group.addoption("--memcheck", action="store_true", help="Run storage tests under Compute Sanitizer")
    group.addoption("--check-linked", action="store_true", help="Compare with the pinned reference binary")


@pytest.fixture(scope="session")
def visible_devices():
    if os.environ.get("PHYSICELL_BACKEND") == "xpu":
        devices = subprocess.check_output(["sycl-ls"], text=True)
        if os.environ.get("PHYSICELL_SYCL_DEVICE") == "cpu":
            return int(":cpu]" in devices)
        return sum(line.startswith("[level_zero:gpu]") for line in devices.splitlines())
    # The driver respects the devices assigned to this process by Slurm.
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return 0
    count = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)):
        return 0
    return count.value


@pytest.fixture(autouse=True)
def check_requirements(request):
    if request.node.get_closest_marker("native_yaml") and not CLI.is_file():
        missing_native(request, "Build project_gpu for direct YAML validation")
    mark = request.node.get_closest_marker("gpu")
    if mark is None:
        return
    required = request.config.getoption("--gpus") if mark.kwargs.get("peers") else 1
    if mark.kwargs.get("peers") and required < 2:
        pytest.fail("Multi-GPU tests require at least two devices")
    found = request.getfixturevalue("visible_devices")
    if found < required:
        message = f"Need {required} devices, found {found}"
        if request.config.getoption("--require-gpu"):
            pytest.fail(message)
        pytest.skip(message)


@pytest.fixture
def native_extension(monkeypatch, request):
    path = os.environ.get("PHYSICELL_TEST_EXTENSION")
    if path is not None:
        name = f"physicell_{os.environ.get('PHYSICELL_BACKEND', 'cuda')}._native"
        spec = spec_from_file_location(name, path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    selected = os.environ.get("PHYSICELL_BACKEND")
    for backend in (selected,) if selected else ("cuda", "xpu"):
        package = f"physicell_{backend}"
        try:
            return import_module(f"{package}._native")
        except ModuleNotFoundError as error:
            if error.name not in (package, f"{package}._native"):
                raise
    missing_native(request, "Install a backend or set PHYSICELL_TEST_EXTENSION")


def missing_native(request, message):
    if request.config.getoption("--require-native"):
        pytest.fail(message)
    pytest.skip(message)


@pytest.fixture(params=["flatbuffer", pytest.param("yaml", marks=pytest.mark.native_yaml)])
def validate_input(request, tmp_path):
    """Run each reader independently, including on single-reader installations."""
    if request.param == "flatbuffer":
        request.getfixturevalue("native_extension")
        return validate_flatbuffer
    return lambda model, error=None: validate_yaml(model, tmp_path, error)
