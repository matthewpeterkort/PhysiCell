"""GPU requirements belong to test selection, never to model configuration."""

import ctypes
import os
import subprocess
import sys
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
from mechanism_cases import CLI, validate_flatbuffer, validate_yaml


def pytest_addoption(parser):
    group = parser.getgroup("physicell")
    group.addoption(
        "--build-dir", default="build/fp64", help="Directory with the matching C++ test executables"
    )
    group.addoption("--native-contracts", action="store_true", help="Audit complete dual-reader selection")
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
        if not Path(path).is_file():
            pytest.fail(contract_error(request.node, f"missing PHYSICELL_TEST_EXTENSION={path}"))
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
        pytest.fail(contract_error(request.node, message))
    pytest.skip(message)


VALIDATED = pytest.StashKey[bool]()


@pytest.fixture(params=["flatbuffer", pytest.param("yaml", marks=pytest.mark.native_yaml)])
def validate_input(request, tmp_path):
    """Run each reader independently, including on single-reader installations."""
    if request.param == "flatbuffer":
        request.getfixturevalue("native_extension")

    def validate(model, error=None):
        if request.param == "flatbuffer":
            validate_flatbuffer(model, error)
        else:
            validate_yaml(model, tmp_path, error)
        request.node.stash[VALIDATED] = True

    return validate


def contract_error(item, reason):
    path, line, _ = item.location
    return (
        f"{path}:{line + 1}: PC001 {item.name}: {reason}\n"
        "Fix: Mark mechanism cases @pytest.mark.native and use tests/python/conftest.py's "
        "validate_input fixture. Run make check-native-contracts with both readers enabled."
    )


def contract_errors(items):
    cases = {}
    for item in items:
        if item.get_closest_marker("gpu"):
            continue
        fixtures = item.fixturenames
        native = item.get_closest_marker("native")
        if "validate_input" not in fixtures:
            if item.get_closest_marker("native_binary") or item.get_closest_marker("native_yaml"):
                continue
            code = getattr(item.obj, "__code__", None)
            if (
                native
                or "native_extension" in fixtures
                or item.path.name == "test_mechanism_contracts.py"
                or (code and ("validate_native" in code.co_names or "--validate" in code.co_consts))
            ):
                yield contract_error(item, "validation bypasses validate_input")
            continue
        if not native:
            yield contract_error(item, "missing native marker")
        # Pytest may renumber direct parameter indices across the reader product.
        # The same objects are reused across variants, including unhashable inputs.
        spec = getattr(item, "callspec", None)
        params = spec.params if spec else {}
        key = (
            item.parent.nodeid,
            item.originalname,
            tuple(sorted((k, id(v)) for k, v in params.items() if k != "validate_input")),
        )
        _, readers = cases.setdefault(key, (item, set()))
        readers.add(spec.params.get("validate_input") if spec else None)
    if not cases:
        yield (
            "tests/python/integration/test_mechanism_contracts.py:1: PC001 no dual-reader cases collected\n"
            "Fix: Restore @pytest.mark.native tests using validate_input in test_mechanism_contracts.py."
        )
    for item, readers in cases.values():
        if readers != {"flatbuffer", "yaml"}:
            yield contract_error(item, f"expected flatbuffer and yaml, collected {readers}")


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_collection_modifyitems(config, items):
    if not config.getoption("--native-contracts"):
        return (yield)
    errors = list(contract_errors(items))
    required = [
        item for item in items if item.get_closest_marker("native") and not item.get_closest_marker("gpu")
    ]
    result = yield
    selected = set(items)
    errors.extend(
        contract_error(item, "required validation deselected") for item in required if item not in selected
    )
    if errors:
        raise pytest.UsageError("\n".join(errors))
    return result


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    strict = item.config.getoption("--native-contracts")
    required = item.config.getoption("--require-native") and (
        item.get_closest_marker("native") or item.get_closest_marker("native_yaml")
    )
    if not (strict or required):
        return report
    if report.skipped:
        report.outcome = "failed"
        report.longrepr = contract_error(item, f"required validation skipped ({report.longrepr})")
    elif strict and report.when == "call" and report.passed and "validate_input" in item.fixturenames:
        if not item.stash.get(VALIDATED, False):
            report.outcome = "failed"
            report.longrepr = contract_error(item, "call validate_input(model) to exercise this reader")
    return report
