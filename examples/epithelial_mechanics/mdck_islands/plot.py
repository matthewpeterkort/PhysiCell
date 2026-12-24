"""Plot island-level evidence with the same scales for each density."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from archive import read_yaml
from compare import arrays, cohort

METRICS = (
    ("boundary_shift_um", "Change in equivalent radius", "µm", None),
    ("speed_rms_um_min", "RMS speed", "µm/min", None),
    ("velocity_correlation", "Velocity correlation at 25–50 µm", "correlation", 1),
    ("traction_rms_pa", "RMS traction", "Pa", None),
    ("radial_traction_pa", "Edge traction · outward positive", "Pa", -1),
    ("mean_normal_pa", "Mean normal stress · radial bins", "Pa", "mean"),
    ("max_shear_pa", "Maximum shear · radial bins", "Pa", "mean"),
)


def plot(cache, batch, stress, output, *, baseline="base01", overlays=(), label="Sheet", residuals=False):
    cfg = read_yaml("comparison.yaml")
    measured, reference = cohort(cache, baseline, cfg)
    _, sheet = cohort(cache, batch, cfg, stress)
    colors = ["#00867c", "#8d3a8c", "#2575c2", "#af2738"]
    if len(overlays) >= len(colors):
        raise ValueError("At most three additional cohorts can be distinguished")
    additional = [(cohort(cache, name, cfg, None if folder == "-" else folder)[1], title)
                  for name, folder, title in overlays]
    fig, axes = plt.subplots(len(METRICS), 2, figsize=(12, 16), sharex=True, sharey="row")
    for row, (key, title, unit, detail) in enumerate(METRICS):
        obs, original = arrays(measured, reference, key)
        _, current = arrays(measured, sheet, key)
        series = [] if residuals else [(obs, "Measured", "#172b49")]
        series.append((original, "Disk", "#bd5b14"))
        for i, (extra, title_extra) in enumerate(additional):
            series.append((arrays(measured, extra, key)[1], title_extra, colors[i]))
        series.append((current, label, colors[len(additional)]))
        for col, ax in enumerate(axes[row]):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e0e5e5", zorder=0)
            ax.axhline(0, lw=.7, color="#a2b1b8")
            if col == 0:
                ax.set_ylabel(unit)
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=6)
            for values, legend, color in series:
                if values is None:
                    continue
                data = values[col]
                if values is not obs:
                    data = data.mean(axis=1)
                    if residuals:
                        data = data - obs[col]
                if detail == "mean":
                    data = data.mean(axis=-1)
                elif detail is not None:
                    data = data[..., detail]
                t = np.arange(data.shape[1]) * cfg["interval_min"]
                if data.shape[1] == cfg["expected_images"] - 1:
                    t = t + cfg["interval_min"]/2
                ax.fill_between(t, data.min(axis=0), data.max(axis=0), alpha=.1, color=color, lw=0)
                ax.plot(t, data.mean(axis=0), color=color, label=legend, lw=2)
            if row == len(METRICS) - 1:
                ax.set_xlabel("Minutes since first image")
                ax.set_xticks([0, 30, 60, 90, 120, 150, 170])
            ax.set_xlim(0, 170)
    fig.subplots_adjust(left=.095, right=.97, top=.895, bottom=.065, hspace=.46, wspace=.17)
    heading = "S1   /   Residuals" if residuals else "S1   /   MDCK islands"
    fig.text(.095, .97, heading, fontsize=20, fontweight="bold")
    intro = "Prediction minus measurement." if residuals else "Lines show four-island means."
    fig.text(.095, .945, intro + " Shading spans four islands. Each simulated island averages three seeds.",
             fontsize=11)
    for x, title in [(.095, "Low density"), (.567, "High density")]:
        fig.text(x, .925, title, fontsize=14, color="#172b49", fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.98, .991),
               frameon=False, ncol=len(series), fontsize=10)
    fig.text(.095, .022, "Disk forces lack a vector traction readout. Sheet inputs include synthetic kinetics. Stress is inferred from traction.",
             fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("stress")
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", default="base01")
    parser.add_argument("--overlay", action="append", nargs=3, metavar=("BATCH", "STRESS", "LABEL"))
    parser.add_argument("--label", default="Sheet")
    parser.add_argument("--residuals", action="store_true")
    args = parser.parse_args()
    plot(args.cache, args.batch, args.stress, args.output, baseline=args.baseline,
         overlays=args.overlay or (), label=args.label, residuals=args.residuals)
