"""GPU requirements belong to test selection, never to model configuration."""

import ctypes

import pytest


def pytest_addoption(parser):
    group = parser.getgroup("physicell")
    group.addoption(
        "--build-dir", default="build/fp64", help="Directory with the matching C++ test executables"
    )
    group.addoption("--require-gpu", action="store_true", help="Fail if a requested GPU test cannot run")
    group.addoption("--gpus", type=int, default=2, help="Number of peers for multi-GPU tests")
    group.addoption("--memcheck", action="store_true", help="Run storage tests under Compute Sanitizer")
    group.addoption("--check-linked", action="store_true", help="Compare with the pinned reference binary")


@pytest.fixture(scope="session")
def visible_devices():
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
def check_device_requirement(request):
    mark = request.node.get_closest_marker("gpu")
    if mark is None:
        return
    required = request.config.getoption("--gpus") if mark.kwargs.get("peers") else 1
    if mark.kwargs.get("peers") and required < 2:
        pytest.fail("Multi-GPU tests require at least two devices")
    found = request.getfixturevalue("visible_devices")
    if found < required:
        message = f"Need {required} CUDA devices, found {found}"
        if request.config.getoption("--require-gpu"):
            pytest.fail(message)
        pytest.skip(message)
