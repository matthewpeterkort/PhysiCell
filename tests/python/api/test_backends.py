"""Exercise backend selection without loading either GPU runtime."""

from unittest.mock import Mock, call

import physicell_api as api
import pytest
from physicell import Model, runner


@pytest.fixture
def load(monkeypatch):
    monkeypatch.delenv("PHYSICELL_BACKEND", raising=False)
    load = Mock()
    monkeypatch.setattr(runner, "import_module", load)
    return load


def test_prefer_cuda(load):
    assert runner._select_backend() is load.return_value
    load.assert_called_once_with("physicell_cuda._native")
    load.return_value.check_device.assert_called_once_with()


@pytest.mark.parametrize(
    "failure",
    [
        ModuleNotFoundError(name="physicell_cuda"),
        ImportError("libcuda.so.1 unavailable"),
        RuntimeError("No CUDA device is visible"),
    ],
)
def test_fall_back_to_xpu_before_launch(load, failure):
    cuda, xpu = Mock(), Mock()
    if isinstance(failure, RuntimeError):
        cuda.check_device.side_effect = failure
        load.side_effect = [cuda, xpu]
    else:
        load.side_effect = [failure, xpu]
    assert runner._select_backend() is xpu
    assert load.call_args_list == [call("physicell_cuda._native"), call("physicell_xpu._native")]
    xpu.check_device.assert_called_once_with()


def test_explicit_backend_never_falls_back(load, monkeypatch):
    monkeypatch.setenv("PHYSICELL_BACKEND", "xpu")
    load.return_value.check_device.side_effect = RuntimeError("No Intel device")
    with pytest.raises(RuntimeError, match="No Intel device"):
        runner._select_backend()
    load.assert_called_once_with("physicell_xpu._native")


def test_invalid_backend(load, monkeypatch):
    monkeypatch.setenv("PHYSICELL_BACKEND", "unknown")
    with pytest.raises(ValueError, match="cuda or xpu"):
        runner._select_backend()
    load.assert_not_called()


def test_analysis_install_reports_extras_before_creating_output(load, tmp_path):
    load.side_effect = [ModuleNotFoundError(name=f"physicell_{name}") for name in ("cuda", "xpu")]
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match=r"physicell\[cuda\].*physicell\[xpu\]"):
        Model().simulate(output_dir=output)
    assert not output.exists()


def test_never_retry_failed_simulation_on_another_gpu(load, tmp_path):
    load.return_value.simulate_flatbuffer.side_effect = RuntimeError("failure during simulation")
    with pytest.raises(RuntimeError, match="failure during simulation"):
        Model().simulate(output_dir=tmp_path / "run")
    load.assert_called_once_with("physicell_cuda._native")
    load.return_value.simulate_flatbuffer.assert_called_once()


@pytest.mark.native_binary
def test_native_validation_does_not_require_visible_gpu(load):
    model = Model(settings=api.Model(overall=api.Overall(max_time=1)))
    model.validate()
    load.assert_not_called()
    model.validate_native()
    load.return_value.validate_flatbuffer.assert_called_once_with(model.to_bytes())
    load.return_value.check_device.assert_not_called()
