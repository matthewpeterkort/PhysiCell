"""Open or export a finite sheet from a saved snapshot and its input model."""

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
import yaml
from physicell import Snapshot
from physicell.visualization import sheet_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--vtp", type=Path, help="Save closed solids with cell IDs and force data")
    parser.add_argument("--png", type=Path, help="Render off-screen")
    parser.add_argument("--height-um", type=float, help="Use a flat height instead of volume conservation")
    parser.add_argument("--scalar", default="sheet_area_um2")
    parser.add_argument("--label", default="Cell sheet")
    parser.add_argument("--focus", type=float, nargs=3, metavar=("X", "Y", "WIDTH_UM"))
    args = parser.parse_args()
    model = yaml.safe_load(args.model.read_text())
    law = model["finite_voronoi"]
    frame = Snapshot(args.snapshot)
    columns = [args.scalar]
    if law.get("basal_fibers"):
        columns.extend(["sheet_fiber_recruitment", "sheet_aligned_load_pN", "sheet_isotropic_load_pN",
                        "sheet_crawl_force_pN", "sheet_edge_drive_pN"])
    if law.get("anchorage"):
        columns.append("sheet_drag_pN_min_per_um")
    mesh = sheet_mesh(frame, law["radius_um"], *columns, height_um=args.height_um)
    if args.vtp:
        mesh.save(args.vtp)
        if not args.png:
            return
    view = pv.Plotter(off_screen=bool(args.png), window_size=(1500, 1000))
    view.set_background("#101d27")
    if args.scalar == "sheet_fiber_recruitment":
        span, title = [0, 1], "Recruited fraction"
    else:
        span = np.percentile(frame.cell_column(args.scalar), [2, 98])
        title = args.scalar
    view.add_mesh(mesh, scalars=args.scalar, clim=span, cmap="viridis", ambient=.29, diffuse=.76,
                  show_scalar_bar=not args.png, scalar_bar_args=dict(title=title, color="white", n_labels=5))
    contours = mesh.extract_feature_edges(feature_angle=45, manifold_edges=False)
    view.add_mesh(contours, color="#132835", line_width=1.35, lighting=False)
    heading = f"{args.label}    |    {frame.simulation_time:g} min    |    {frame.cell_count:,} cells"
    x, y, width = args.focus or (*mesh.center[:2], (mesh.bounds[1]-mesh.bounds[0])*1.35)
    target = np.array([x, y, 0])
    view.camera_position = [target + [width*.3, -width, width*.85], target, (0, 0, 1)]
    view.enable_parallel_projection()
    view.camera.parallel_scale = width/3
    view.reset_camera_clipping_range()
    if not args.png:
        view.add_text(heading, position="upper_left", color="white", font_size=13)
        view.show()
        return
    from matplotlib import pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    image = view.screenshot(return_img=True)
    view.close()
    figure = plt.figure(figsize=(10, 7.65), facecolor="#101d27")
    ax = figure.add_axes([0, 0, 1, .871])
    ax.imshow(image)
    ax.axis("off")
    figure.text(.023, .949, heading, color="white", weight="bold", fontsize=13)
    figure.text(.023, .902, f"Field width {width:g} µm", color="#b6cdda", fontsize=10)
    scale = ScalarMappable(norm=Normalize(*span), cmap="viridis")
    legend = figure.colorbar(scale, cax=figure.add_axes([.697, .946, .269, .012]), orientation="horizontal")
    legend.set_ticks(np.linspace(*span, 5))
    legend.ax.tick_params(colors="white", labelsize=8, length=2)
    legend.outline.set_visible(False)
    figure.text(.675, .945, title, ha="right", color="white", fontsize=10)
    figure.savefig(args.png, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
