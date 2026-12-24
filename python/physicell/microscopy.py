"""Measurements shared by microscope images and simulated projections.

Centroids are (x, y) in zero-based pixel coordinates. All times are minutes.
Missing or unobservable measurements remain NaN.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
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


def _disk(shape, xy, radius_um, pixel_um):
    x, y = xy
    height, width = shape
    r = _pixels(radius_um, pixel_um)
    left, right = max(0, math.ceil(x - r)), min(width, math.floor(x + r) + 1)
    top, bottom = max(0, math.ceil(y - r)), min(height, math.floor(y + r) + 1)
    if left >= right or top >= bottom:
        return np.s_[:0, :0], np.empty((0, 0), dtype=bool)
    rows, cols = np.ogrid[top:bottom, left:right]
    return np.s_[top:bottom, left:right], (rows - y) ** 2 + (cols - x) ** 2 <= r * r


def project_nuclei(shape, xy, radii_um, *, pixel_um, wet_mask=None):
    """Rasterize disks into one foreground mask and individual areas before overlap."""
    mask = np.zeros(shape, dtype=bool)
    areas = []
    for center, radius in zip(_centers(xy), radii_um, strict=True):
        region, disk = _disk(shape, center, radius, pixel_um)
        if wet_mask is not None:
            disk &= wet_mask[region]
        mask[region] |= disk
        areas.append(np.count_nonzero(disk))
    return mask, np.asarray(areas)


@dataclass(frozen=True, kw_only=True)
class NuclearProjection:
    """Approximate occlusion using opaque disks, with the camera above or below the plate."""

    camera: Literal["above", "below"]
    pixel_um: float
    minimum_visible_fraction: float

    def __post_init__(self):
        if (self.camera not in ("above", "below") or not math.isfinite(self.pixel_um) or self.pixel_um <= 0
                or not 0 < self.minimum_visible_fraction <= 1):
            raise ValueError("Specify a camera side, positive pixel size and a visible fraction in (0,1]")

    def visible_fractions(self, shape, xyz_um, nuclear_volumes):
        """Fractions of projected in-frame areas free of strictly nearer nuclei."""
        positions = np.asarray(xyz_um, dtype=float)
        volume = np.asarray(nuclear_volumes, dtype=float)
        if (positions.shape != (len(volume), 3) or volume.ndim != 1 or not np.isfinite(positions).all()
                or not np.isfinite(volume).all() or (volume < 0).any()):
            raise ValueError("Supply finite XYZ centers and nonnegative nuclear volumes")
        radii = np.cbrt(volume * (3 / (4 * np.pi)))
        centers = positions[:, :2] / self.pixel_um
        depth = positions[:, 2] if self.camera == "below" else -positions[:, 2]
        front = np.full(shape, np.inf)
        fractions = np.zeros(len(volume))
        for i in np.argsort(depth):
            if not radii[i]:
                continue
            region, disk = _disk(shape, centers[i], radii[i], self.pixel_um)
            area = np.count_nonzero(disk)
            if area:
                visible = disk & (front[region] >= depth[i])
                fractions[i] = np.count_nonzero(visible) / area
                front[region][visible] = depth[i]
        return fractions


def nuclear_coverage(mask, xy, areas_px, *, radius_um, pixel_um, wet_mask=None):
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
    dry = None if wet_mask is None else np.pad(np.cumsum(~wet_mask, axis=1, dtype=np.int64), ((0, 0), (1, 0)))
    result = np.full(len(areas), np.nan)
    for i, (x, y) in enumerate(centers):
        if not (r <= x <= width - 1 - r and r <= y <= height - 1 - r):
            continue
        if dry is not None and (dry[y + rows, x + half_width + 1] != dry[y + rows, x - half_width]).any():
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
        return {"nuclear": n, "ring": c, "ratio": ratio, "valid": valid}

    def image(self, intensities, nucleus_mask, ring_mask):
        data = np.asarray(intensities, dtype=float)
        n, c = np.asarray(nucleus_mask, dtype=bool), np.asarray(ring_mask, dtype=bool)
        if n.shape != data.shape or c.shape != n.shape or (n & c).any():
            raise ValueError("Use disjoint nuclear and ring masks in image coordinates")
        return self.measure(*(data[m].mean() if m.any() else math.nan for m in (n, c)))


@dataclass(frozen=True, kw_only=True)
class ReporterRescoring:
    """A threshold and sampling schedule applied to frozen channel measurements."""

    reporter: Reporter
    threshold: float
    positive_below: bool = True
    sampling_interval_min: float | None = None
    sample_times_min: tuple[float, ...] | None = None
    sampling_origin_min: float = 0

    def __post_init__(self):
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("Reporter threshold must be finite and nonnegative")
        if type(self.positive_below) is not bool:
            raise ValueError("positive_below must be a boolean")
        if not math.isfinite(self.sampling_origin_min):
            raise ValueError("Sampling origin must be finite")
        if self.sampling_interval_min is not None and (
            not math.isfinite(self.sampling_interval_min) or self.sampling_interval_min <= 0
        ):
            raise ValueError("Sampling interval must be finite and positive")
        if self.sampling_interval_min is not None and self.sample_times_min is not None:
            raise ValueError("Choose a sampling interval or explicit sample times")
        if self.sample_times_min is not None:
            times = self.sample_times_min
            if (not times or not all(math.isfinite(t) for t in times)
                    or any(right <= left for left, right in zip(times, times[1:]))):
                raise ValueError("Explicit sample times must be finite, nonempty and strictly increasing")


def rescore_reporter_lifetimes(lifetimes: Iterable[Mapping], channels: Iterable[Mapping], *,
                               plan: ReporterRescoring) -> list[dict]:
    """Rescore reporter calls without changing native lifetime events.

    Channel rows need cell_id, time_min, nuclear and ring values. Lifetime
    rows need cell_id, generation, start_min, end_min and outcome. Channel
    values are frozen regional means, so backgrounds and thresholds can be
    changed here; masks and segmentation cannot be reconstructed from them.
    Sampling selects exact stored frames and never interpolates.
    """
    life_rows = list(lifetimes)
    channel_rows = list(channels)

    def number(row, name, *, optional=False):
        value = row.get(name)
        if optional and value in (None, ""):
            return None
        try:
            result = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Missing or invalid {name} in reanalysis input") from error
        if not math.isfinite(result):
            if optional:
                return None
            raise ValueError(f"Non-finite {name} in reanalysis input")
        return result

    frame_times = set()
    by_cell_time = {}
    for row in channel_rows:
        try:
            cell = str(row["cell_id"])
        except KeyError as error:
            raise ValueError("Channel rows need cell_id") from error
        time = number(row, "time_min")
        key = cell, round(time, 7)
        if key in by_cell_time:
            raise ValueError("Duplicate channel reading for one cell and frame")
        by_cell_time[key] = row
        frame_times.add(round(time, 7))
    if frame_times:
        latest_frame = max(frame_times)
    else:
        latest_frame = -math.inf

    if not frame_times:
        scheduled = []
    elif plan.sample_times_min is not None:
        scheduled = [round(t, 7) for t in plan.sample_times_min if t <= latest_frame + 1e-7]
    elif plan.sampling_interval_min is not None:
        first_life_start = min((number(life, "start_min") for life in life_rows), default=plan.sampling_origin_min)
        first = math.ceil((first_life_start - plan.sampling_origin_min) / plan.sampling_interval_min - 1e-10)
        last = math.floor((latest_frame - plan.sampling_origin_min) / plan.sampling_interval_min + 1e-10)
        scheduled = [round(plan.sampling_origin_min + index * plan.sampling_interval_min, 7)
                     for index in range(first, last + 1)]
    else:
        scheduled = sorted(frame_times)

    seen_lifetimes = set()
    result = []
    for life in life_rows:
        try:
            cell = str(life["cell_id"])
            generation = int(life["generation"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Lifetime rows need cell_id and integer generation") from error
        identity = cell, generation
        if identity in seen_lifetimes:
            raise ValueError("Duplicate cell lifetime identity")
        seen_lifetimes.add(identity)
        start, end = number(life, "start_min"), number(life, "end_min")
        if end < start:
            raise ValueError("Lifetime end precedes birth")
        expected = [t for t in scheduled if start <= t < end]
        present = [by_cell_time.get((cell, t)) for t in expected]
        missing_samples = sum(row is None for row in present)
        readings = []
        invalid_readings = 0
        for time, sample in zip(expected, present, strict=True):
            if sample is None:
                continue
            nuclear = number(sample, "nuclear", optional=True)
            ring = number(sample, "ring", optional=True)
            measured = plan.reporter.measure(
                np.asarray([math.nan if nuclear is None else nuclear]),
                np.asarray([math.nan if ring is None else ring]))
            if not bool(measured["valid"][0]):
                invalid_readings += 1
                continue
            ratio = float(measured["ratio"][0])
            positive = ratio < plan.threshold if plan.positive_below else ratio >= plan.threshold
            readings.append((time, positive))

        positives = [index for index, (_, positive) in enumerate(readings) if positive]
        crossing_status = "unobserved" if not readings else "right_censored"
        lower = upper = None
        missing_between = 0
        if positives:
            positive_index = positives[0]
            upper = readings[positive_index][0]
            prior_negative = [time for time, positive in readings[:positive_index] if not positive]
            if prior_negative:
                crossing_status = "interval_censored"
                lower = prior_negative[-1]
                valid_times = {time for time, _ in readings}
                missing_between = sum(lower < time < upper and time not in valid_times for time in expected)
            else:
                crossing_status = "left_censored"
        elif readings and str(life.get("outcome", "")) not in ("", "right_censored"):
            crossing_status = "competing_event"

        row = {
            "cell_id": cell,
            "generation": generation,
            "native_outcome": life.get("outcome", ""),
            "native_start_min": start,
            "native_end_min": end,
            "native_origin_min": number(life, "origin_min", optional=True),
            "native_s_entry_min": number(life, "s_entry_min", optional=True),
            "native_synthesis_min": number(life, "synthesis_min", optional=True),
            "native_s_exit_min": number(life, "s_exit_min", optional=True),
            "native_commitment_min": number(life, "commitment_min", optional=True),
            "native_division_min": number(life, "division_min", optional=True),
            "native_death_min": number(life, "death_min", optional=True),
            "native_disposal_min": number(life, "disposal_min", optional=True),
            "optical_crossing_status": crossing_status,
            "optical_positive_below": plan.positive_below,
            "optical_threshold": plan.threshold,
            "optical_ratio": plan.reporter.ratio,
            "optical_nuclear_background": plan.reporter.nuclear_background,
            "optical_ring_background": plan.reporter.ring_background,
            "optical_sampling_interval_min": plan.sampling_interval_min,
            "optical_sampling_origin_min": plan.sampling_origin_min,
            "optical_crossing_lower_min": lower,
            "optical_crossing_upper_min": upper,
            "optical_left_censored": crossing_status == "left_censored",
            "optical_valid_samples": len(readings),
            "optical_invalid_readings": invalid_readings,
            "optical_missing_samples": missing_samples,
            "optical_missing_between_crossing_frames": missing_between,
            "optical_first_valid_min": readings[0][0] if readings else None,
            "optical_last_valid_min": readings[-1][0] if readings else None,
        }
        for event in ("s_entry", "synthesis", "s_exit", "division", "death"):
            event_time = row[f"native_{event}_min"]
            for bound, crossing_time in (("lower", lower), ("upper", upper)):
                row[f"optical_minus_native_{event}_{bound}_min"] = (
                    crossing_time - event_time if crossing_time is not None and event_time is not None else None)
        result.append(row)
    return result


def _series(times, values):
    t, v = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    if t.ndim != 1 or t.shape != v.shape or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Use one value per strictly increasing finite timestamp")
    return t, v


def _bounds_min(bounds):
    values = np.asarray(bounds, dtype=float)
    if values.shape != (2,) or not np.isfinite(values).all() or values[0] >= values[1]:
        raise ValueError("Specify two finite increasing bounds in minutes")
    # Include endpoints rounded one float apart by frame-to-minute conversion.
    return np.nextafter(values, [-np.inf, np.inf])


def msd_exponent(lag_min, msd_um2, *, fit_min):
    """OLS slope with intercept, giving each positive finite MSD bin equal weight."""
    lag, msd = _series(lag_min, msd_um2)
    low, high = _bounds_min(fit_min)
    if low <= 0 or (lag <= 0).any() or (msd < 0).any():
        raise ValueError("Use positive lags and fit bounds, and nonnegative MSD")
    valid = (lag >= low) & (lag <= high) & np.isfinite(msd) & (msd > 0)
    if valid.sum() < 2:
        return math.nan
    return float(np.polyfit(np.log(lag[valid]), np.log(msd[valid]), 1)[0])


def track_msd(observations, *, first_min, interval_min, frames, pixel_um, window_min, lag_min, fit_min):
    """Measure one island in one condition on a regular imaging clock.

    Rows are (segment_id, frame, x_px, y_px) with nonnegative integer IDs
    and zero-based frames. Give each uninterrupted cell identity its own ID.
    Omit missing frames. Within a segment only the two endpoints are required.
    Each valid pair has equal weight. Observation and fit windows are inclusive.
    """
    if (not math.isfinite(first_min) or not math.isfinite(interval_min) or interval_min <= 0
            or not math.isfinite(pixel_um) or pixel_um <= 0
            or not isinstance(frames, (int, np.integer)) or isinstance(frames, bool) or frames <= 0):
        raise ValueError("Supply a finite origin, positive frame count, interval and pixel size")
    start, end = _bounds_min(window_min)
    lag = np.asarray(lag_min, dtype=float)
    steps = np.rint(lag / interval_min)
    if (lag.ndim != 1 or not lag.size or not np.isfinite(lag).all() or (steps < 1).any()
            or (np.diff(steps) <= 0).any()
            or not np.allclose(steps * interval_min, lag, rtol=1e-12, atol=0)):
        raise ValueError("Lags must be increasing positive whole multiples of the frame interval")

    positions = {}
    for segment, frame, x, y in observations:
        if (any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v < 0
                for v in (segment, frame)) or frame >= frames):
            raise ValueError("Use nonnegative integer segment IDs and in-range frame indices")
        key = int(segment), int(frame)
        if key in positions:
            raise ValueError("Duplicate observation for one segment and frame")
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Centroids must be finite")
        positions[key] = float(x), float(y)

    window = {key: xy for key, xy in positions.items() if start <= first_min + key[1] * interval_min <= end}
    counts = np.zeros(len(lag), dtype=int)
    msd = np.full(len(lag), np.nan)
    for i, step in enumerate(map(int, steps)):
        total = 0.0
        count = 0
        for (segment, frame), (x, y) in window.items():
            endpoint = window.get((segment, frame + step))
            if endpoint is not None:
                dx, dy = endpoint[0] - x, endpoint[1] - y
                total += dx * dx + dy * dy
                count += 1
        counts[i] = count
        if count:
            msd[i] = total * pixel_um ** 2 / count
    return {"lag_min": lag, "msd_um2": msd, "pair_counts": counts,
            "gamma": msd_exponent(lag, msd, fit_min=fit_min)}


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
