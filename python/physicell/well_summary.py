"""Summarize complete frames without retaining a table of every cell-time pair."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True, kw_only=True)
class SummaryPlan:
    """Live-cell distributions, substrate exposure and alternative optical cutoffs."""

    columns: tuple[str, ...] = ()
    substrates: tuple[str, ...] = ()
    phases: tuple[str, ...] = ()
    thresholds: tuple[float, ...] = ()

    def __post_init__(self):
        for names in (self.columns, self.substrates, self.phases):
            if (isinstance(names, str) or any(not isinstance(n, str) or not n.strip() for n in names)
                    or len(set(names)) != len(names)):
                raise ValueError("Provide distinct names for summary columns, substrates and phases")
        if any(n in ("ID", "attack_target") for n in self.columns):
            raise ValueError("Do not aggregate cell identifiers")
        if (any(isinstance(n, bool) or not isinstance(n, (int, float)) or not isfinite(n) or n <= 0
                for n in self.thresholds) or len(set(self.thresholds)) != len(self.thresholds)):
            raise ValueError("Provide distinct positive reporter thresholds")

    @classmethod
    def read(cls, config):
        if any(not isinstance(items, (tuple, list)) for items in config.values()):
            raise ValueError("Summary settings require sequences")
        return cls(**{name: tuple(items) for name, items in config.items()})

    def validate(self, plan):
        if set(self.phases) - plan.phase_codes.keys() or "all" in self.phases:
            raise ValueError("A summary must use declared phase names")
        if self.thresholds and (not plan.reporter or "threshold" not in plan.reporter
                                or plan.reporter["threshold"] in self.thresholds):
            raise ValueError("Choose extra thresholds distinct from the primary reporter cutoff")


def _stats(values):
    if not values.size:
        return dict(n=0, positive=0, mean=None, p10=None, median=None, p90=None)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite live-cell measurement in well summary")
    p10, median, p90 = np.percentile(values, (10, 50, 90))
    return dict(n=values.size, positive=np.count_nonzero(values > 0), mean=values.mean(dtype=float),
                p10=p10, median=median, p90=p90)


class WellSummary:
    """Keep native phase, reporter class and extracellular exposure separate."""

    def __init__(self, plan):
        self.plan = plan
        self.cells = []
        self.exposure = []
        self.classification = []

    def sample(self, frame, time, live, codes, addresses):
        config = self.plan.summary
        labels = {c["name"]: c for c in frame.metadata["cells"]["columns"]}
        masks = {"all": live}
        for phase in config.phases:
            masks[phase] = live & (codes == self.plan.phase_codes[phase])
        for name in config.columns:
            if name not in labels or labels[name]["size"] != 1:
                raise ValueError(f"Summary requires a scalar cell column {name!r}")
            values = frame.cell_column(name) if frame.cell_count else np.empty(0)
            for phase, selected in masks.items():
                self.cells.append(dict(time_min=time, phase=phase, column=name, units=labels[name].get("units", ""),
                                       **_stats(values[selected])))
        if not config.substrates:
            return
        units = {s.name: s.units for s in frame.substrates}
        layers = len(frame.mesh.coordinates[2])
        volumes = frame.voxel_volumes_um3().reshape(layers, -1)
        # Sample present cell centers. These are field concentrations, independent
        # of the transport surface or footprint chosen for exchange.
        voxels, inside = addresses
        for name in config.substrates:
            if name not in units:
                raise ValueError(f"Unknown summary substrate {name!r}")
            values = frame.substrate(name)
            profile = values.reshape(layers, -1)
            self.exposure.append(dict(
                time_min=time, substrate=name, units=units[name], live=int(live.sum()),
                bulk=np.average(profile, weights=volumes), bottom=np.average(profile[0], weights=volumes[0]),
                surface=np.average(profile[-1], weights=volumes[-1]), **_stats(values[voxels[inside]])))

    def classify(self, time, field, live, codes, readings):
        # Cross-tabulate on the unmodified frame even if this time is masked
        # in the optical acquisition schedule. Never fill a missing observation.
        plan = self.plan
        cutoffs = [None]
        if readings is not None and "threshold" in plan.reporter:
            cutoffs = [plan.reporter["threshold"], *plan.summary.thresholds]
        for phase, code in plan.phase_codes.items():
            selected = live & (codes == code)
            for threshold in cutoffs:
                row = dict(time_min=time, field=field, phase=phase, native_live=int(selected.sum()),
                           threshold=threshold)
                if threshold is not None:
                    valid = selected & readings["valid"]
                    below = int(np.count_nonzero(valid & (readings["ratio"] < threshold)))
                    row.update(valid=int(valid.sum()), below=below, at_or_above=int(valid.sum()) - below)
                self.classification.append(row)
