"""Display the locked arm and contrast verdicts for the disk, sheet and damped sheet."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

NAMES = {
    "count": "Cell count",
    "area_um2": "Occupied area",
    "density_mm2": "Density",
    "boundary_shift_um": "Boundary change",
    "speed_rms_um_min": "RMS speed",
    "radial_velocity_um_min": "Radial velocity",
    "velocity_correlation": "Velocity correlation",
    "traction_rms_pa": "RMS traction",
    "radial_traction_pa": "Radial traction",
    "mean_normal_pa": "Mean normal stress",
    "max_shear_pa": "Maximum shear",
}
COLORS = {
    "within scale": ("#ceece4", "#064b40"),
    "failed": ("#fedbd2", "#852c17"),
    "unresolved": ("#fff0be", "#755309"),
    "missing": ("#e6e9ed", "#4e5b6e"),
}


def render(folder):
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_position([.025, .045, .95, .92])
    ax.set_xlim(-3, 9.65)
    ax.set_ylim(-2, 14.5)
    ax.axis("off")
    ax.text(-3, 13.82, "S1   /   Density experiment", fontsize=19, weight="bold", color="#14324d")
    ax.text(-3, 13.02, "Each number is RMS error divided by the measured repeatability scale. "
            "A value above 1 exceeds that scale.", fontsize=11, color="#334961")
    for i, label in enumerate(NAMES.values()):
        ax.text(-3, 10.5-i, label, fontsize=11, va="center")
    for column, (batch, heading) in enumerate([("base01", "Original disk"), ("reacharea", "Sheet"),
                                                ("dragarea", "Sheet with relative drag")]):
        start = 3.3*column
        with (folder / f"{batch}-scores.csv").open() as source:
            rows = {(r["metric"], r["arm"]): r for r in csv.DictReader(source)}
        ax.text(start+1.5, 12.05, heading, fontsize=12, ha="center", weight="bold")
        for arm_index, (arm, name) in enumerate([("low", "Low"), ("high", "High"), ("contrast", "Δ")]):
            x = start+arm_index
            ax.text(x+.5, 11.33, name, fontsize=11, ha="center")
            for i, metric in enumerate(NAMES):
                row = rows[(metric, arm)]
                status = row["status"]
                ink, text_color = COLORS[status]
                label = "—" if status == "missing" else f"{float(row['rmse'])/float(row['limit']):.2f}"
                y = 10-i
                ax.add_patch(Rectangle((x+.02, y+.04), .96, .92, facecolor=ink))
                ax.text(x+.5, y+.5, label, ha="center", va="center", color=text_color, fontsize=11)
    for x, (status, (color, _)) in zip((-3, -.25, 2.25, 5.9), COLORS.items(), strict=True):
        label = {"within scale": "Within scale", "failed": "Exceeds scale",
                 "unresolved": "Unresolved contrast", "missing": "No comparable output"}[status]
        ax.add_patch(Rectangle((x, -.99), .23, .51, facecolor=color))
        ax.text(x+.33, -.76, label, va="center", fontsize=10)
    ax.text(-3, -1.72, "Δ = high minus low. A contrast remains unresolved if predicting no difference also falls within scale.",
            fontsize=10, color="#334961")
    fig.savefig(folder/"s1-verdicts.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
