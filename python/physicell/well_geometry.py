"""Physical capacity of a disk or a supplied liquid height map."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .biology import _positive


def grid_shape(domain, *, whole=False):
    def count(a):
        ratio = (float(domain[a + "_max"]) - float(domain[a + "_min"])) / float(domain["d" + a])
        return round(ratio) if whole else math.ceil(1e-16 + ratio)
    return tuple(count(a) for a in "xy")


@dataclass(frozen=True, kw_only=True)
class WellGeometry:
    """A circular wall or x-fastest measured depths. Heights and coordinates are in µm."""

    shape: str
    center_um: tuple[float, float] | None = None
    radius_um: float | None = None
    depths_um: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.shape == "disk":
            if (not isinstance(self.center_um, (tuple, list)) or len(self.center_um) != 2 or
                    not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                            and math.isfinite(x) for x in self.center_um) or self.depths_um is not None):
                raise ValueError("A disk requires a finite center_um pair and a uniform initial depth")
            _positive("radius_um", self.radius_um)
        elif self.shape == "measured":
            if self.center_um is not None or self.radius_um is not None or not self.depths_um:
                raise ValueError("Measured wells require only depths_um")
            for value in self.depths_um:
                _positive("depths_um", value, zero_ok=True)
            if not any(self.depths_um):
                raise ValueError("A measured well must include wet locations")
        else:
            raise ValueError("Well shape must be disk or measured")

    def capacity(self, domain):
        """Return active area in µm² and initial column volumes in µm³."""
        nx, ny = grid_shape(domain, whole=True)
        x0, y0, dx, dy, depth = (float(domain[k]) for k in ("x_min", "y_min", "dx", "dy", "dz"))
        if not all(math.isclose(float(domain[axis + "_max"]), start + width * count,
                                abs_tol=1e-9, rel_tol=1e-12)
                   for axis, start, width, count in (("x", x0, dx, nx), ("y", y0, dy, ny))):
            raise ValueError("Well geometry requires whole lateral voxels")
        if self.shape == "disk":
            x, y = self.center_um
            r = self.radius_um
            if (x - r < x0 or y - r < y0 or x + r > float(domain["x_max"]) or y + r > float(domain["y_max"])):
                raise ValueError("Disk outside well grid")
            area = math.pi * r * r
            active = [(x0 + (i + 0.5) * dx - x)**2 + (y0 + (j + 0.5) * dy - y)**2 <= r * r
                      for j in range(ny) for i in range(nx)]
            count = sum(active)
            if count == 0:
                raise ValueError("Disk does not contain any grid centers")
            share = area * depth / count
            return area, tuple(share if present else 0. for present in active)
        if len(self.depths_um) != nx * ny:
            raise ValueError("Measured well needs one depth per lateral voxel")
        area = dx * dy * sum(v > 0 for v in self.depths_um)
        return area, tuple(v * dx * dy for v in self.depths_um)

    def _settings(self):
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def read(cls, row):
        settings = dict(row)
        for k in ("center_um", "depths_um"):
            if k in settings:
                if not isinstance(settings[k], (tuple, list)):
                    raise ValueError(f"{k} must be a list")
                settings[k] = tuple(float(x) if isinstance(x, str) else x for x in settings[k])
        if isinstance(settings.get("radius_um"), str):
            settings["radius_um"] = float(settings["radius_um"])
        return cls(**settings)
