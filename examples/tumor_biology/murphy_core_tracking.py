"""Brightfield spheroid segmentation and tracking helpers.

Thresholds and analysis options are explicit caller inputs; radii and offsets
are pixel-equivalent and normalized by the segmented outer radius. Frame times
assume frames span a caller-supplied duration evenly. No images, overlays or
download paths are embedded.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

CORE_FRACTION = 0.05
OUTER_FRACTION = 0.80
SENSITIVITY_FRACTIONS = (0.04, 0.05, 0.06)
MIN_COMPONENT_AREA = 20
MIN_CORE_AREA = 100


def _require_cv2():
    if cv2 is None:
        raise RuntimeError("OpenCV is required for brightfield tracking")


def fit_background(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    xn = np.linspace(-1.0, 1.0, w)[None, :]
    yn = np.linspace(-1.0, 1.0, h)[:, None]
    border = (np.abs(xn) > 0.95) | (np.abs(yn) > 0.95)
    artifact = (xx > 0.80 * w) & (yy > 0.85 * h)
    use = border & ~artifact
    x = np.broadcast_to(xn, (h, w))[use]
    y = np.broadcast_to(yn, (h, w))[use]
    design = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    coeffs, *_ = np.linalg.lstsq(design, gray[use], rcond=None)
    s0, sx, sy, sxx, sxy, syy = coeffs
    return s0 + sx * xn + sy * yn + sxx * xn * xn + sxy * xn * yn + syy * yn * yn


def ring_fit(mask: np.ndarray) -> tuple[float, float, float]:
    ys, xs = np.where(mask)
    if len(xs) < 10:
        raise ValueError("mask has too few pixels")
    cx0 = (xs.min() + xs.max()) / 2.0
    cy0 = (ys.min() + ys.max()) / 2.0
    d = np.sqrt((xs - cx0) ** 2 + (ys - cy0) ** 2)
    selected = d > 0.65 * np.percentile(d, 95)
    if selected.sum() < 10:
        selected = d > 0.5 * np.percentile(d, 95)
    x = xs[selected].astype(float)
    y = ys[selected].astype(float)
    design = np.column_stack([x, y, np.ones_like(x)])
    sol, *_ = np.linalg.lstsq(design, -(x * x + y * y), rcond=None)
    cx = -sol[0] / 2.0
    cy = -sol[1] / 2.0
    radius = math.sqrt(max(0.0, sol[0] ** 2 / 4.0 + sol[1] ** 2 / 4.0 - sol[2]))
    return float(cx), float(cy), float(radius)


def _components(mask: np.ndarray, min_area: int = MIN_COMPONENT_AREA,
                exclude_artifact: bool = True) -> tuple[list[dict], np.ndarray]:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    h, w = mask.shape
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.arange(count) > 0
    keep &= areas >= min_area
    if exclude_artifact:
        artifact = (stats[:, cv2.CC_STAT_LEFT] > 0.80 * w) & (stats[:, cv2.CC_STAT_TOP] > 0.85 * h)
        keep &= ~artifact
    components = []
    for label in np.flatnonzero(keep):
        x, y, bw, bh, area = (int(v) for v in stats[label])
        cx, cy = (float(v) for v in centroids[label])
        components.append({
            "label": int(label), "area": int(area), "bbox": (x, y, bw, bh),
            "centroid": (cx, cy), "radius_px": math.sqrt(area / math.pi),
        })
    components.sort(key=lambda item: item["area"], reverse=True)
    return components, labels


def _outer(correction: np.ndarray, background: np.ndarray, outer_fraction: float) -> dict:
    components, labels = _components(
        correction > (1.0 - outer_fraction) * background, min_area=100
    )
    if not components:
        raise ValueError("no spheroid component found")
    best = components[0]
    return {
        "area": best["area"], "radius": best["radius_px"],
        "cx": best["centroid"][0], "cy": best["centroid"][1],
        "mask": labels == best["label"],
    }


def _core(correction: np.ndarray, background: np.ndarray, outer: dict,
          core_fraction: float) -> dict:
    mask = (correction > (1.0 - core_fraction) * background) & outer["mask"]
    components, _ = _components(mask)
    if not components:
        return {
            "core_present": False, "core_area_px2": 0, "core_total_area_px2": 0,
            "core_radius_px": 0.0, "core_cx_px": None, "core_cy_px": None,
            "core_offset_px": None, "core_offset_over_outer_radius": None,
            "core_fragments": 0, "core_area_fraction_outer": 0.0,
        }
    main = components[0]
    total_area = sum(component["area"] for component in components)
    significant = [
        component for component in components
        if component["area"] >= max(50, 0.05 * main["area"])
    ]
    offset = math.hypot(main["centroid"][0] - outer["cx"], main["centroid"][1] - outer["cy"])
    return {
        "core_present": main["area"] >= MIN_CORE_AREA,
        "core_area_px2": main["area"],
        "core_total_area_px2": int(total_area),
        "core_radius_px": main["radius_px"],
        "core_cx_px": main["centroid"][0],
        "core_cy_px": main["centroid"][1],
        "core_offset_px": offset,
        "core_offset_over_outer_radius": offset / outer["radius"],
        "core_fragments": len(significant),
        "core_area_fraction_outer": total_area / outer["area"],
    }


def analyze_frame(gray: np.ndarray, *, core_fraction: float = CORE_FRACTION,
                  outer_fraction: float = OUTER_FRACTION,
                  sensitivity_fractions: tuple[float, ...] = ()) -> dict:
    _require_cv2()
    background = fit_background(np.asarray(gray, dtype=float))
    correction = background - gray
    outer = _outer(correction, background, outer_fraction)
    core = _core(correction, background, outer, core_fraction)
    result = {
        "outer_area_px2": outer["area"],
        "outer_radius_px": outer["radius"],
        "outer_cx_px": outer["cx"],
        "outer_cy_px": outer["cy"],
        **core,
    }
    if sensitivity_fractions:
        sensitivity = {}
        for fraction in sensitivity_fractions:
            measured = core if math.isclose(fraction, core_fraction) else _core(
                correction, background, outer, fraction
            )
            sensitivity[f"{fraction:.2f}"] = {
                "core_area_px2": measured["core_area_px2"],
                "core_radius_px": measured["core_radius_px"],
                "core_offset_over_outer_radius": measured["core_offset_over_outer_radius"],
                "core_fragments": measured["core_fragments"],
            }
        result["sensitivity"] = sensitivity
    return result


def track_video(path: Path, duration_hours: float, *, core_fraction: float = CORE_FRACTION,
                outer_fraction: float = OUTER_FRACTION) -> list[dict]:
    _require_cv2()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"unable to open movie: {path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    rows = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(float)
        metrics = analyze_frame(
            gray, core_fraction=core_fraction, outer_fraction=outer_fraction,
            sensitivity_fractions=SENSITIVITY_FRACTIONS,
        )
        time_hours = index * duration_hours / max(1, frame_count - 1)
        rows.append({"frame_index": index, "time_hours": time_hours, **metrics})
        index += 1
    capture.release()
    if not rows:
        raise ValueError(f"no frames decoded from movie: {path}")
    return rows


def summarize_track(rows: list[dict]) -> dict:
    if not rows:
        return {}
    present = [row for row in rows if row.get("core_present")]
    first, last = rows[0], rows[-1]
    offset_rows = [row for row in rows if row.get("core_offset_over_outer_radius") is not None]
    max_offset = max(offset_rows, key=lambda row: row["core_offset_over_outer_radius"], default=None)
    min_area = min(present, key=lambda row: row["core_area_px2"], default=None)
    max_area = max(present, key=lambda row: row["core_area_px2"], default=None)
    sensitivity = {}
    fractions = sorted({key for row in rows for key in row.get("sensitivity", {})})
    for key in fractions:
        entries = [row["sensitivity"][key] for row in rows if key in row.get("sensitivity", {})]
        offsets = [entry["core_offset_over_outer_radius"] for entry in entries
                   if entry["core_offset_over_outer_radius"] is not None]
        radii = [entry["core_radius_px"] for entry in entries if entry["core_area_px2"] > 0]
        sensitivity[key] = {
            "max_core_offset_over_outer_radius": max(offsets) if offsets else None,
            "min_core_radius_px": min(radii) if radii else 0.0,
            "max_core_radius_px": max(radii) if radii else 0.0,
            "max_core_fragments": max(entry["core_fragments"] for entry in entries),
        }
    return {
        "frame_count": len(rows),
        "duration_hours": last["time_hours"],
        "initial_outer_radius_px": first["outer_radius_px"],
        "final_outer_radius_px": last["outer_radius_px"],
        "outer_growth_fraction": last["outer_radius_px"] / first["outer_radius_px"] - 1.0,
        "initial_core_radius_px": first["core_radius_px"],
        "final_core_radius_px": last["core_radius_px"],
        "max_core_radius_px": max_area["core_radius_px"] if max_area else 0.0,
        "min_core_radius_px": min_area["core_radius_px"] if min_area else 0.0,
        "min_core_area_time_hours": min_area["time_hours"] if min_area else None,
        "min_core_area_px2": min_area["core_area_px2"] if min_area else None,
        "initial_core_to_outer_radius": first["core_radius_px"] / first["outer_radius_px"],
        "final_core_to_outer_radius": last["core_radius_px"] / last["outer_radius_px"],
        "max_core_offset_px": max_offset["core_offset_px"] if max_offset else None,
        "max_core_offset_over_outer_radius": (
            max_offset["core_offset_over_outer_radius"] if max_offset else None
        ),
        "max_core_offset_time_hours": max_offset["time_hours"] if max_offset else None,
        "final_core_offset_over_outer_radius": last.get("core_offset_over_outer_radius"),
        "core_present_frames": len(present),
        "max_core_fragments": max(row.get("core_fragments", 0) for row in rows),
        "threshold_sensitivity": sensitivity,
        "caveats": [
            "Radii and offsets are pixel-equivalent and normalized to the outer radius without an embedded scale bar.",
            "Frame times assume exported frames span the supplied duration evenly.",
            "Projection tracking does not directly measure out-of-plane mass; sensitivity is computed on every frame.",
        ],
    }


def write_track_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "frame_index", "time_hours", "outer_area_px2", "outer_radius_px",
        "outer_cx_px", "outer_cy_px", "core_present", "core_area_px2",
        "core_total_area_px2", "core_radius_px", "core_cx_px", "core_cy_px",
        "core_fragments", "core_offset_px", "core_offset_over_outer_radius",
        "core_area_fraction_outer",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in keys})
