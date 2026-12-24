"""Audit registration, adhesion and the components of edge traction before motion."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile as tf
import yaml
from archive import ARMS, read_yaml
from fields import forces, sample_mask
from matplotlib.lines import Line2D
from measure import read_frames, read_grid
from prepare import coating_fraction
from report import table
from traction import substrate_resultant, traction_field


def centroid(mask, pixel):
    return (np.array(np.nonzero(mask)[::-1]).mean(axis=1)+1)*pixel


def edge_panel(ax, path, mask, support, cfg):
    phase = tf.imread(path / f"c2_{path.name}.tif", key=0)
    middle = int(np.mean(np.nonzero(mask)[0]))
    edge = np.flatnonzero(mask[middle])[-1]
    extent = 112
    crop = np.s_[middle-extent:middle+extent, edge-extent:edge+extent]
    frame = phase[crop]
    lo, hi = np.percentile(frame, [2, 97])
    ax.imshow(frame, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    for region, color in [(mask, "#17dbff"), (support, "#ff9825")]:
        ax.contour(region[crop], levels=(.5,), colors=color, linewidths=1.6)
    ax.set_title(f"{path.parent.name.capitalize()} density   /   {path.name[-2:]}", loc="left", fontsize=12)
    ax.axis("off")
    if path.name == "island01":
        ax.plot([12, 12+50/cfg["pixel_um"]], [204]*2, lw=3, color="white")
        ax.text(12, 195, "50 µm", color="white", fontsize=10, weight="bold")


def audit(cache, batch, path, cfg, mask, phase):
    case = f"{path.parent.name}-{path.name}-baseline-{cfg['seeds'][0]}-{cfg['segmentation']['prominence_log']}"
    source = cache / "inputs" / batch / f"{case}.yaml"
    settings = yaml.load(source.read_text(), Loader=yaml.CSafeLoader)
    frame = next(read_frames(cache / batch / case, cfg))
    p = frame.cell_column("position")[:, :2].astype(float)
    area = frame.cell_column("plate_area_um2").astype(float)
    radius = np.sqrt(area/np.pi)
    elastic = frame.cell_column("sheet_elastic_force_pN").astype(float)
    if settings["finite_voronoi"].get("normal_drag_pN_min_per_um", 0):
        raise ValueError("This two-component decomposition excludes relative drag")
    total = substrate_resultant(p, radius, elastic, settings, frame)
    x, y, data = read_grid(path, "traction", cfg)
    fields = {"observed": data["tx"][..., 0]+1j*data["ty"][..., 0]}
    for label, value in (("elastic", elastic), ("repulsion", total-elastic), ("combined", total)):
        fields[label] = traction_field(p, value, x, y, cfg)
    offset = centroid(phase, cfg["pixel_um"]) - centroid(mask, cfg["pixel_um"])
    center = np.average(p, weights=area, axis=0)
    disk = read_yaml("boundary.yaml")["pattern"]["nominal"]
    disk.update(center_x_um=center[0], center_y_um=center[1])
    covered = coating_fraction(np.c_[p, area], disk)
    result = dict(arm=path.parent.name, island=path.name, dx_um=offset[0], dy_um=offset[1],
                  mask_iou=(phase & mask).sum() / (phase | mask).sum(),
                  cells=len(p), cells_touching_exterior=np.sum(covered < 1),
                  cells_beyond_coating=np.sum(covered == 0),
                  uncoated_contact_fraction=np.average(1-covered, weights=area))
    for label, support in (("archive", mask), ("phase", phase)):
        region = sample_mask(support, x, y)
        for source, field in fields.items():
            values = forces(field, x, y, region, cfg)
            result[f"{label}_{source}_edge_pa"] = values["radial_traction_pa"][-1]
            if source == "observed":
                inside = values["traction_rms_pa"]
                result[f"{label}_exterior_ratio"] = values["exterior_rms_pa"]/inside
                result[f"{label}_far_exterior_ratio"] = values["far_exterior_rms_pa"]/inside
        np.testing.assert_allclose(result[f"{label}_combined_edge_pa"], result[f"{label}_elastic_edge_pa"] +
                                   result[f"{label}_repulsion_edge_pa"], atol=1e-10)
    return result


def main(cache, batch, output):
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    fig, axes = plt.subplots(2, 4, figsize=(13, 7))
    rows = []
    for arm, panels in zip(ARMS, axes, strict=True):
        for ax, path in zip(panels, sorted((cache / "data" / arm).glob("island*")), strict=True):
            mask = tf.imread(path / "domain.tif", key=0) > 0
            with np.load(cache / "segments_phase" / arm / path.name / "phase.npz") as data:
                phase = data["mask"]
            edge_panel(ax, path, mask, phase, cfg)
            rows.append(audit(cache, batch, path, cfg, mask, phase))
    output.mkdir(parents=True, exist_ok=True)
    table(output / "initial-edge.csv", rows)
    fig.subplots_adjust(left=.02, right=.98, bottom=.025, top=.882, hspace=.17, wspace=.05)
    fig.text(.02, .943, "Island edges at the first image", fontsize=18, fontweight="bold")
    handles = [Line2D([], [], color=color, lw=3) for color in ("#17dbff", "#ff9825")]
    fig.legend(handles, ["Archived mask", "Phase estimate"], loc="upper right",
               bbox_to_anchor=(.98, .986), ncol=2, frameon=False, fontsize=12)
    fig.savefig(output / "s1-masks.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.cache, args.batch, args.output)
