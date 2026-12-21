"""Measurements shared by microscope images and simulated projections.

Centroids are (x, y) in zero-based pixel coordinates. All times are minutes.
Missing or unobservable measurements remain NaN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np


def _pixels(radius_um: float, pixel_um: float) -> float:
    if not all(math.isfinite(x) and x > 0 for x in (radius_um, pixel_um)):
        raise ValueError("Supply a positive physical radius and pixel size")
    return radius_um / pixel_um


def _centers(xy):
    centers = np.asarray(xy, dtype=float).reshape(-1, 2)
    if not np.isfinite(centers).all():
        raise ValueError("Centroids must be finite")
    return centers


def project_nuclei(shape, xy, radii_um, *, pixel_um):
    """Rasterize disks into one foreground mask and individual areas before overlap."""
    centers = _centers(xy)
    mask = np.zeros(shape, dtype=bool)
    height, width = mask.shape
    areas = []
    for (x, y), radius in zip(centers, radii_um, strict=True):
        r = _pixels(radius, pixel_um)
        left, right = max(0, math.ceil(x - r)), min(width, math.floor(x + r) + 1)
        top, bottom = max(0, math.ceil(y - r)), min(height, math.floor(y + r) + 1)
        if left >= right or top >= bottom:
            areas.append(0)
            continue
        rows, cols = np.ogrid[top:bottom, left:right]
        disk = (rows - y) ** 2 + (cols - x) ** 2 <= r * r
        mask[top:bottom, left:right] |= disk
        areas.append(np.count_nonzero(disk))
    return mask, np.asarray(areas)


def nuclear_coverage(mask, xy, areas_px, *, radius_um, pixel_um):
    """Count foreground in a complete disk, excluding the focal nuclear area.

    Each focal nucleus must fit within its disk. Union masks count a shared
    pixel once. Row prefix sums avoid rescanning the whole disk per cell.
    """
    r = _pixels(radius_um, pixel_um)
    foreground = np.asarray(mask, dtype=bool)
    centers = np.floor(_centers(xy) + 0.5).astype(int)
    areas = np.asarray(areas_px, dtype=float)
    if foreground.ndim != 2 or areas.shape != (len(centers),) or not np.all(np.isfinite(areas) & (areas >= 0)):
        raise ValueError("Supply a 2D mask and one nonnegative area per centroid")
    height, width = foreground.shape
    rows = np.arange(-math.floor(r), math.floor(r) + 1)
    half_width = np.floor(np.sqrt(r * r - rows ** 2)).astype(int)
    prefix = np.pad(np.cumsum(foreground, axis=1, dtype=np.int64), ((0, 0), (1, 0)))
    result = np.full(len(areas), np.nan)
    for i, (x, y) in enumerate(centers):
        if not (r <= x <= width - 1 - r and r <= y <= height - 1 - r):
            continue
        total = (prefix[y + rows, x + half_width + 1] - prefix[y + rows, x - half_width]).sum()
        if areas[i] > total:
            raise ValueError("Focal nuclear area exceeds foreground inside the measurement disk")
        result[i] = (total - areas[i]) / (math.pi * r * r)
    return result


def maternal_mean(times, coverage, *, division, window, interval):
    """Mean on [division - window, division) for a single uninterrupted lifetime."""
    times, coverage = _series(times, coverage)
    if not all(math.isfinite(x) and x > 0 for x in (window, interval)):
        raise ValueError("Window and frame interval must be positive")
    count = round(window / interval)
    if not count or not math.isclose(count * interval, window):
        raise ValueError("The maternal window must contain whole frames")
    selected = (times >= division - window) & (times < division)
    if selected.sum() != count or not np.allclose(np.diff(times[selected]), interval, atol=1e-8, rtol=0):
        return math.nan
    return float(coverage[selected].mean())


@dataclass(frozen=True, kw_only=True)
class Reporter:
    """Backgrounds and raw readings use the same intensity units."""

    ratio: Literal["nuclear/ring", "ring/nuclear"]
    nuclear_background: float
    ring_background: float

    def __post_init__(self):
        if self.ratio not in ("nuclear/ring", "ring/nuclear") or not all(
            math.isfinite(v) for v in (self.nuclear_background, self.ring_background)
        ):
            raise ValueError("Declare the reporter direction and finite channel backgrounds")

    def measure(self, nuclear, ring):
        n, c = np.broadcast_arrays(np.asarray(nuclear, dtype=float), np.asarray(ring, dtype=float))
        a, b = n - self.nuclear_background, c - self.ring_background
        if self.ratio == "ring/nuclear":
            a, b = b, a
        valid = np.isfinite(a) & np.isfinite(b) & (a >= 0) & (b > 0)
        ratio = np.divide(a, b, out=np.full(a.shape, np.nan), where=valid)
        return {"nuclear": n, "ring": c, "ratio": ratio}

    def image(self, intensities, nucleus_mask, ring_mask):
        data = np.asarray(intensities, dtype=float)
        n, c = np.asarray(nucleus_mask, dtype=bool), np.asarray(ring_mask, dtype=bool)
        if n.shape != data.shape or c.shape != n.shape or (n & c).any():
            raise ValueError("Use disjoint nuclear and ring masks in image coordinates")
        return self.measure(*(data[m].mean() if m.any() else math.nan for m in (n, c)))


def _series(times, values):
    t, v = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    if t.ndim != 1 or t.shape != v.shape or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Use one value per strictly increasing finite timestamp")
    return t, v


def aligned_values(times, values, *, birth, onset, offsets, end):
    """Sample exact frames only. Missing onset or a different lifetime gives NaN."""
    times, values = _series(times, values)
    result = np.full(len(offsets), np.nan)
    if onset is None or not birth <= onset <= end:
        return result
    for i, offset in enumerate(offsets):
        target = onset + offset
        matches = np.flatnonzero(np.isclose(times, target, rtol=0, atol=1e-7))
        if birth <= target <= end and len(matches) == 1:
            result[i] = values[matches[0]]
    return result


def marker_counts(times, intervals, *, appearance_delay, persistence, resolution_um):
    """Count connected groups of fluorescent sites with supplied optical resolution.

    Each row is (x_um, y_um, formation_time, resolution_time_or_None, detected).
    Detection flags can come from a measured visibility model. Coordinates
    refer to a registered nucleus. Disappearance is exclusive.
    """
    if not all(math.isfinite(v) and v >= 0 for v in (appearance_delay, persistence, resolution_um)):
        raise ValueError("Marker delays and optical resolution must be finite and nonnegative")
    sites = []
    for x, y, formed, resolved, detected in intervals:
        if not all(map(math.isfinite, (x, y, formed))) or (
            resolved is not None and (not math.isfinite(resolved) or resolved < formed)
        ):
            raise ValueError("Invalid site or resolution time")
        if detected:
            sites.append((x, y, formed + appearance_delay, math.inf if resolved is None else resolved + persistence))
    result = []
    for t in times:
        points = [(x, y) for x, y, start, stop in sites if start <= t < stop]
        groups = 0
        while points:
            frontier = [points.pop()]
            groups += 1
            while frontier:
                p = frontier.pop()
                near = [q for q in points if math.dist(p, q) <= resolution_um]
                for q in near:
                    points.remove(q)
                frontier.extend(near)
        result.append(groups)
    return np.asarray(result)


def fiber_counts(*, pulse_start, pulse_end, active_at_start, stalled, restarted, new_origins):
    """Score one labeled cohort. New initiations never enter the restart denominator."""
    numbers = (active_at_start, stalled, restarted, new_origins)
    if not all(math.isfinite(x) and x >= 0 for x in numbers) or stalled + restarted > active_at_start:
        raise ValueError("Fork measurements must be consistent with the labeled cohort")
    duration = pulse_end - pulse_start
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Specify the labeling interval")
    return {
        "start_min": pulse_start, "end_min": pulse_end, "labeled_forks": active_at_start,
        "stalled_fraction": stalled / active_at_start if active_at_start else math.nan,
        "restarted_fraction": restarted / active_at_start if active_at_start else math.nan,
        "origins_per_min": new_origins / duration,
    }


def labeled_forks(frames, *, substep_min):
    """Follow the first stop and first restart of forks active at the first image.

    Requires one image per chemistry substep of the same S phase. Uniform
    marking within each cohort and no selective termination before completion
    are the same reductions as the native fork model. The initial label is
    censored at completion or loss of the cell.
    """
    prior = identity = previous = None
    for row in frames:
        t = float(row["time"])
        active, stopped, fired, restarted, collapsed, finished = (
            float(row[key]) for key in ("active_forks", "stalled_forks", "fired_origins", "restarted_forks",
                                        "collapsed_forks", "completed_forks"))
        if prior is None:
            start, labeled, initial = t, active, fired
            stalled = recovered = lost = 0.0
            progressing = labeled
        else:
            if not math.isclose(t - previous, substep_min, abs_tol=1e-6):
                raise ValueError("Label inference requires every chemistry substep")
            if finished > prior[5] or fired < prior[2] or float(row.get("dead", 0)) or row.get("ID") != identity:
                break
            new = 2 * (fired - prior[2])
            resumed, failed = restarted - prior[3], collapsed - prior[4]
            entering = stopped - prior[1] + resumed + failed
            at_risk = prior[0] + new
            stop = progressing * min(1, max(0, entering / at_risk)) if at_risk else 0
            resume = stalled * min(1, max(0, resumed / prior[1])) if prior[1] else 0
            loss = stalled * min(1, max(0, failed / prior[1])) if prior[1] else 0
            progressing -= stop
            recovered += resume
            lost += loss
            stalled = max(0, stalled + stop - resume - loss)
            yield {"start_min": start, "time_min": t, "labeled": labeled, "still_active": progressing,
                   "first_stall_unresolved": stalled, "ever_restarted": recovered,
                   "collapsed_before_restart": lost, "new_origins": fired - initial,
                   "fraction_still_stalled": stalled / labeled if labeled else None,
                   "fraction_restarted": recovered / labeled if labeled else None}
        prior = active, stopped, fired, restarted, collapsed, finished
        identity, previous = row.get("ID"), t
