"""Route a cell-free sample from a recorded withdrawal to one or more wells."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .biology import _positive
from .fluid import LiquidEvent, WellFluid, liquid_receipts
from .model import Model
from .snapshot import Snapshot


@dataclass(frozen=True, kw_only=True)
class MediumTransfer:
    """An instantaneous transfer in the recipient's clock. Both volumes are in mL."""

    donor_time: float
    time: float
    volume_ml: float
    replace_ml: float

    def __post_init__(self):
        for key in ("donor_time", "time", "replace_ml"):
            _positive(key, getattr(self, key), zero_ok=True)
        _positive("volume_ml", self.volume_ml)


class ConditionedMedium:
    """Finite stock from one donor run. A new instance is an independent experiment."""

    def __init__(self, donor: Model, directory: str | Path):
        folder = Path(directory)
        frame = Snapshot(folder / "initial.json")
        program = WellFluid.read(donor.settings["well_fluid"])
        if tuple(f.name for f in frame.substrates) != tuple(
                f["name"] for f in donor.settings["microenvironment_setup"]["substrates"]):
            raise ValueError("Donor fields disagree with the supplied model")
        records = liquid_receipts(folder / "medium_events.csv", donor, frame)
        dt = float(donor.settings["overall"]["dt_diffusion"])
        self._stock = {}
        self._concentrations = {}
        before_ml = program.initial_ml
        for event in program.events:
            if event.withdraw_ml and not event.return_sample:
                step = round(event.time / dt)
                self._stock[event.time] = event.withdraw_ml
                self._concentrations[event.time] = {
                    field.name: records[step, field.name][1] / (before_ml * 1e9) for field in frame.substrates
                }
            before_ml = event.remaining(before_ml)

    def available_ml(self, donor_time: float) -> float:
        return self._stock.get(donor_time, 0.)

    def deliver(self, recipient: Model, transfer: MediumTransfer) -> Model:
        """Return a new model and spend stock only after the recipient validates."""
        source = transfer.donor_time
        if transfer.volume_ml > self.available_ml(source):
            raise ValueError("Insufficient recorded withdrawal for this transfer")
        event = LiquidEvent(time=transfer.time, withdraw_ml=transfer.replace_ml, evaporate_ml=0,
                            add_ml=transfer.volume_ml, fresh_mM=dict(self._concentrations[source]))
        program = WellFluid.read(recipient.settings["well_fluid"])
        events = tuple(sorted((*program.events, event), key=lambda item: item.time))
        delivered = Model(settings=recipient.settings, input_root=recipient.input_root,
                          well_fluid=replace(program, events=events))
        delivered.validate()
        self._stock[source] -= transfer.volume_ml
        return delivered
