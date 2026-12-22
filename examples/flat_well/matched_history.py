"""Check a same-build intervention contrast without changing restore fingerprints."""

import csv
import math
import struct
from itertools import zip_longest
from pathlib import Path

from physicell.lineage import read_events


def _prefix(folder, filename, at):
    path = Path(folder) / filename
    if not path.exists():
        raise ValueError(f"Missing history {path}")
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if float(row["time"]) <= at:
                yield row


def require_common_history(left, right, *, at_min, checkpoints=None):
    """Reject the first unequal observed state. Only checkpoints certify hidden state."""
    if not math.isfinite(at_min) or at_min < 0:
        raise ValueError("Expected a finite intervention time")
    if checkpoints is None:
        last = None
        for a, b in zip_longest(*(_prefix(d, "cell_readouts.csv", at_min) for d in (left, right))):
            if not a or not b:
                raise ValueError("Different numbers of observed cells before intervention")
            for field in sorted(a.keys() & b.keys() | {"fired_dormant_origins"}):
                if float(a.get(field, 0)) != float(b.get(field, 0)):
                    raise ValueError(f"Pre-intervention {field} differs at {a['time']} min, ID {a['ID']}")
            last = float(a["time"])
        if last != at_min:
            raise ValueError("Missing intervention image")
        raise ValueError("Equal observations alone cannot certify hidden state. Supply checkpoints.")
    for folder in (left, right):
        if not all((Path(folder) / name).exists() for name in ("lineage.csv", "cell_fate.csv")):
            raise ValueError("Missing native lineage or fate events")
    def events(folder):
        return sorted((e.time, e.kind, e.cell, e.detail) for e in read_events(Path(folder)) if e.time <= at_min)
    for a, b in zip_longest(events(left), events(right)):
        if a != b:
            raise ValueError(f"Pre-intervention events differ at {a} vs {b}")
    # Compare captured state, including clocks, RNG, cell columns and field.
    # Different future schedules change the input fingerprint and file checksum.
    # Native restore always validates both against its own unchanged model.
    def payload(path):
        with Path(path).open("rb") as f:
            header = f.read(36)
            if len(header) != 36 or header[:8] != b"PCCUDA01" or struct.unpack_from("<d", header, 28)[0] != at_min:
                raise ValueError("Expected a native checkpoint at the intervention time")
            yield header[:16] + header[24:]
            remaining = Path(path).stat().st_size - 36 - 8
            if remaining <= 0:
                raise ValueError("Truncated checkpoint")
            while remaining:
                chunk = f.read(min(remaining, 1 << 20))
                if not chunk:
                    raise ValueError("Truncated checkpoint")
                yield chunk
                remaining -= len(chunk)
    x, y = checkpoints
    for i, (a, b) in enumerate(zip_longest(payload(x), payload(y))):
        if a != b:
            raise ValueError(f"Pre-intervention state differs in checkpoint block {i}")
