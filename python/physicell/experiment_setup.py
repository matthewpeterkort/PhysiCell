"""Lower author-facing well environment and numerical settings into native input."""

from collections.abc import Mapping
from math import isfinite

_CLOCKS = {
    "diffusion_step_min": "dt_diffusion",
    "mechanics_step_min": "dt_mechanics",
    "phenotype_step_min": "dt_phenotype",
}


def environment_settings(environment):
    setup = {key: environment[key] for key in ("substrates", "options") if key in environment}
    native = {"microenvironment_setup": setup} if setup else {}
    native.update({key: environment[key] for key in ("buffer_model", "matrix", "vascular_supply") if key in environment})
    return native


def numerical_settings(numerics):
    if not isinstance(numerics, Mapping) or numerics.keys() != _CLOCKS.keys() or any(
            type(value) not in (int, float) or not isfinite(value) or value <= 0 for value in numerics.values()):
        raise ValueError("Numerics requires positive finite diffusion, mechanics and phenotype steps in minutes")
    return {"overall": {"time_units": "min", "space_units": "micron",
                        **{native: numerics[key] for key, native in _CLOCKS.items()}}}
