"""Explore the reconstructed day-21 tissue in a native PyVista window."""

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv

DAY_21 = Path(__file__).resolve().parent / "results" / "pbt025-day21.vtp"
STATUS_COLORS = {
    "Marker-negative": "#c8dae8",
    "Marker-positive, live": "#14b5a2",
    "Dying tissue": "#faaf27",
    "CAR T": "#d62c5d",
}
TYPE_COLORS = {
    "Tissue": "#c8dae8",
    "EGFR CAR T": "#d62c5d",
    "IL13 CAR T": "#14b5a2",
    "HER2 CAR T": "#faaf27",
}


def central_slab(tissue: pv.PolyData) -> pv.PolyData:
    """Select cell centers in a 480 × 320 × 40 µm box around the injection region."""
    x, y, z = tissue.points.T
    center = (abs(x) <= 240) & (abs(y) <= 160) & (abs(z) <= 20)
    return tissue.extract_points(center, adjacent_cells=False).cast_to_poly_points()


def tissue_view(tissue: pv.PolyData, *, slab: bool = False, color_by: str = "status") -> pv.Plotter:
    """Build a rotatable full-tissue view, optionally with a magnified central section."""
    by_type = color_by == "cell_type" or "marker_positive" not in tissue.point_data
    colors = TYPE_COLORS if by_type else STATUS_COLORS
    palette = np.array([pv.Color(c).int_rgb for c in colors.values()], dtype=np.uint8)
    clouds = [tissue, central_slab(tissue)] if slab else [tissue]
    view = pv.Plotter(
        shape=(1, len(clouds)),
        window_size=(1500, 564) if slab else (1200, 800),
        border=False,
        title="Glioblastoma and CAR T cells",
    )
    view.set_background("white")
    for panel, cloud in enumerate(clouds):
        view.subplot(0, panel)
        if by_type:
            group = cloud["cell_type"].astype(int)
        else:
            group = np.where(cloud["dead"] > 0, 2, cloud["marker_positive"].astype(np.uint8))
            group[cloud["cell_type"] != 0] = 3
        actor = view.add_mesh(
            cloud,
            scalars=palette[group],
            rgb=True,
            style="points_gaussian",
            render_points_as_spheres=True,
            emissive=False,
        )
        actor.mapper.scale_array = "radius"
        if slab:
            title = "Central slab   /   40 µm thick" if panel else "Full tissue"
            view.add_text(title, position=(36, 517), color="#142c43", font_size=12)
        else:
            view.add_legend(
                list(colors.items()), face="circle", bcolor="#142c43", size=(0.26, 0.12), loc="upper left"
            )
        view.camera_position = [
            (0, 0, 900) if panel else (1500, -2800, 1550),
            (0, 0, 0),
            (0, 1, 0) if panel else (0, 0, 1),
        ]
        view.enable_parallel_projection()
        view.camera.parallel_scale = 213 if panel else 746
        view.reset_camera_clipping_range()
    return view


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path, nargs="?", default=DAY_21, help="VTK cell cloud (.vtp)")
    parser.add_argument("--slab", action="store_true", help="show the central section alongside the tissue")
    parser.add_argument("--color-by", choices=("status", "cell_type"), default="status")
    args = parser.parse_args()
    tissue = pv.read(args.frame)
    if not isinstance(tissue, pv.PolyData) or not {"radius", "cell_type", "dead"} <= set(tissue.point_data):
        parser.error("expected a glioblastoma cell cloud with radius, cell_type and dead")
    if not np.isin(tissue["cell_type"], [0, 1, 2, 3]).all():
        parser.error("expected the four glioblastoma cell types")
    tissue_view(tissue, slab=args.slab, color_by=args.color_by).show()


if __name__ == "__main__":
    main()
