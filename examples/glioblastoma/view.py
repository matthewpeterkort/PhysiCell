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
STATUS_CAR_COLORS = {
    "EGFR CAR T": "#d62c5d",
    "IL13 CAR T": "#8754a1",
    "HER2 CAR T": "#2457ad",
}
CELL_FIELDS = ("ID", "radius", "cell_type", "dead", "marker_positive")
INK = "#18314a"


def central_slab(tissue: pv.PolyData) -> pv.PolyData:
    """Select cell centers in a 480 × 320 × 40 µm box around the injection region."""
    x, y, z = tissue.points.T
    center = (abs(x) <= 240) & (abs(y) <= 160) & (abs(z) <= 20)
    return tissue.extract_points(center, adjacent_cells=False).cast_to_poly_points()


def snapshot_units(tissue):
    time = tissue.field_data.get("simulation_time")
    time_units = tissue.field_data.get("time_units", [""])[0]
    space_units = tissue.field_data.get("space_units", [""])[0]
    space_units = "µm" if space_units in ("micron", "microns", "um") else space_units
    if time is None:
        caption = "Time unavailable"
    elif time_units == "min":
        caption = f"Day {time[0] / 1440:g} · {time[0]:,g} min"
    else:
        caption = f"Time {time[0]:,g} {time_units}".rstrip()
    return caption, space_units


def describe_cell(points, index, space_units):
    lines = [str(points.field_data["population"][0])]
    if "ID" in points.point_data:
        lines.append(f"Cell ID  {points['ID'][index]}")
    x, y, z = points.points[index]
    units = f" {space_units}" if space_units else ""
    lines.extend([
        f"X  {x:.2f}{units}   Y  {y:.2f}{units}",
        f"Z  {z:.2f}{units}   Radius  {points['radius'][index]:.2f}{units}",
        f"Type  {list(TYPE_COLORS)[int(points['cell_type'][index])]}",
        f"Death flag  {int(points['dead'][index])}",
    ])
    if int(points["cell_type"][index]) == 0 and "marker_positive" in points.point_data:
        marker = "positive" if points["marker_positive"][index] else "negative"
        lines.append(f"Marker status  {marker}")
    return "\n".join(lines)


def population_ids(cloud, by_type, split_car):
    cell_type = cloud["cell_type"].astype(int)
    if by_type:
        return cell_type
    status = np.where(cloud["dead"] > 0, 2, cloud["marker_positive"].astype(bool))
    return np.where(cell_type == 0, status, cell_type + 2 if split_car else 3)


def set_tissue_camera(view, slab):
    view.camera_position = [
        (0, 0, 900) if slab else (1500, -2800, 1550),
        (0, 0, 0),
        (0, 1, 0) if slab else (0, 0, 1),
    ]
    view.enable_parallel_projection()
    view.camera.parallel_scale = 213 if slab else 746
    view.reset_camera_clipping_range()


def interactive_tissue_view(tissue, by_type, slab):
    colors = TYPE_COLORS if by_type else {
        **{label: color for label, color in STATUS_COLORS.items() if label != "CAR T"},
        **STATUS_CAR_COLORS,
    }
    view = pv.Plotter(
        shape=(1, 2), col_weights=(320, 660), window_size=(980, 720), border=False,
        title="Glioblastoma and CAR T cells",
    )
    caption, space_units = snapshot_units(tissue)
    checked = np.ones(len(colors), dtype=bool)
    counts = np.zeros(len(colors), dtype=int)
    actors = {}
    tab_buttons = []
    population_buttons = []
    population_labels = []
    active_tab = None
    prompt = "Right-click a cell to inspect it."

    view.set_background("#eef3f7")
    view.add_text("Glioblastoma tissue", position=(20, 658), font_size=16, color=INK)
    view.add_text(caption, position=(20, 625), font_size=12, color=INK)
    view.add_text("Populations", position=(20, 535), font_size=13, color=INK)
    selection = view.add_text("", position=(20, 258), font_size=11, color=INK)
    view.add_text("Cell inspection", position=(20, 209), font_size=13, color=INK)
    details = view.add_text(prompt, position=(20, 187), font_size=10, color=INK)
    details.GetTextProperty().SetVerticalJustificationToTop()

    def update_visibility():
        all_button.GetRepresentation().SetState(int(checked.all()))
        for index, button in enumerate(population_buttons):
            button.GetRepresentation().SetState(int(checked[index]))
        for index, actor in actors.items():
            actor.SetVisibility(bool(checked[index]))
        selection.SetInput(f"{counts[checked].sum():,} of {counts.sum():,} cells shown")
        details.SetInput(prompt)
        view.render()

    def toggle_population(index, visible):
        checked[index] = visible
        update_visibility()

    def show_tab(index):
        nonlocal active_tab, counts
        for tab_index, button in enumerate(tab_buttons):
            button.GetRepresentation().SetState(int(tab_index == index))
        if active_tab == index:
            view.render()
            return

        active_tab = index
        cloud = central_slab(tissue) if index else tissue
        view.subplot(0, 1)
        for actor in actors.values():
            view.remove_actor(actor, render=False)
        actors.clear()
        view.remove_bounds_axes()
        title = "Central slab · 480 × 320 × 40 µm" if index else "Full tissue"
        if not cloud.n_points:
            title += " · No cells"
        view.add_text(title, name="tissue-view-title", position="upper_left", color=INK, font_size=12, render=False)
        counts = np.zeros(len(colors), dtype=int)
        if cloud.n_points:
            group = population_ids(cloud, by_type, split_car=True)
            counts = np.bincount(group, minlength=len(colors))
            for population, (label, color) in enumerate(colors.items()):
                if not counts[population]:
                    continue
                selected = group == population
                points = pv.PolyData(cloud.points[selected])
                for field in CELL_FIELDS:
                    if field in cloud.point_data:
                        points[field] = cloud[field][selected]
                points.field_data["population"] = [label]
                actor = view.add_mesh(
                    points, color=color, style="points_gaussian", render_points_as_spheres=True,
                    emissive=False, reset_camera=False, render=False,
                )
                actor.mapper.scale_array = "radius"
                actors[population] = actor
            unit_label = f" ({space_units})" if space_units else ""
            view.show_bounds(
                mesh=cloud, location="outer", ticks="outside", bold=False, font_size=10, color=INK,
                xtitle=f"X{unit_label}", ytitle=f"Y{unit_label}", ztitle=f"Z{unit_label}",
                show_zaxis=not index, n_xlabels=4, n_ylabels=4, n_zlabels=3, render=False,
            )
        set_tissue_camera(view, bool(index))
        view.subplot(0, 0)
        for label, name, count in zip(population_labels, colors, counts):
            label.SetInput(f"{name}  ({count:,})")
        update_visibility()

    def pick_cell(_, picker):
        points = pv.wrap(picker.GetDataSet())
        index = picker.GetPointId()
        if points is not None and index >= 0 and "population" in points.field_data:
            details.SetInput(describe_cell(points, index, space_units))
            view.render()

    for index, (x, name) in enumerate(((20, "Full tissue"), (159, "Central slab"))):
        tab_buttons.append(view.add_checkbox_button_widget(
            lambda _, index=index: show_tab(index), value=index == int(slab), position=(x, 578),
            size=20, border_size=2, color_on="#2457ad", color_off="#d1d5db",
        ))
        view.add_text(name, position=(x + 27, 578), font_size=11, color=INK)

    def toggle_all(visible):
        checked[:] = visible
        update_visibility()

    all_button = view.add_checkbox_button_widget(
        toggle_all, value=True, position=(20, 500), size=20, border_size=2, color_on=INK, color_off="#d1d5db",
    )
    view.add_text("All populations", position=(51, 500), font_size=11, color=INK)
    for index, (label, color) in enumerate(colors.items()):
        y = 469 - 31 * index
        population_buttons.append(view.add_checkbox_button_widget(
            lambda visible, index=index: toggle_population(index, visible), value=True,
            position=(20, y), size=20, border_size=2, color_on=color, color_off="#d1d5db",
        ))
        population_labels.append(view.add_text(label, position=(51, y), font_size=11, color=INK))

    def click_tab_label(position):
        x, y = position
        if 578 <= y <= 601:
            if 47 <= x < 145:
                show_tab(0)
            elif 186 <= x < 300:
                show_tab(1)

    view.track_click_position(click_tab_label, side="left")
    view.enable_point_picking(
        pick_cell, picker="point", tolerance=0.008, use_picker=True, show_message=False, show_point=False,
    )
    view.subplot(0, 1)
    view.set_background("white")
    view.add_axes()
    show_tab(int(slab))
    return view


def tissue_view(
    tissue: pv.PolyData, *, slab: bool = False, color_by: str = "status", controls: bool = False,
) -> pv.Plotter:
    """Build the desktop viewer or the notebook's figure."""
    by_type = color_by == "cell_type" or "marker_positive" not in tissue.point_data
    if controls:
        return interactive_tissue_view(tissue, by_type, slab)

    colors = TYPE_COLORS if by_type else STATUS_COLORS
    palette = np.array([pv.Color(c).int_rgb for c in colors.values()], dtype=np.uint8)
    clouds = [tissue, central_slab(tissue)] if slab else [tissue]
    view = pv.Plotter(
        shape=(1, len(clouds)), window_size=(1500, 564) if slab else (1200, 800),
        border=False, title="Glioblastoma and CAR T cells",
    )
    view.set_background("white")
    for panel, cloud in enumerate(clouds):
        view.subplot(0, panel)
        group = population_ids(cloud, by_type, split_car=False)
        actor = view.add_mesh(
            cloud, scalars=palette[group], rgb=True, style="points_gaussian",
            render_points_as_spheres=True, emissive=False,
        )
        actor.mapper.scale_array = "radius"
        if slab:
            title = "Central slab   /   40 µm thick" if panel else "Full tissue"
            view.add_text(title, position=(36, 517), color=INK, font_size=12)
        else:
            view.add_legend(
                list(colors.items()), face="circle", bcolor=INK, size=(0.26, 0.12), loc="upper left",
            )
        set_tissue_camera(view, bool(panel))
    return view


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path, nargs="?", default=DAY_21, help="VTK cell cloud (.vtp)")
    parser.add_argument("--slab", action="store_true", help="open on the central slab tab")
    parser.add_argument("--color-by", choices=("status", "cell_type"), default="status")
    args = parser.parse_args()
    tissue = pv.read(args.frame)
    if not isinstance(tissue, pv.PolyData) or not {"radius", "cell_type", "dead"} <= set(tissue.point_data):
        parser.error("expected a glioblastoma cell cloud with radius, cell_type and dead")
    if not np.isin(tissue["cell_type"], [0, 1, 2, 3]).all():
        parser.error("expected the four glioblastoma cell types")
    tissue_view(tissue, slab=args.slab, color_by=args.color_by, controls=True).show()


if __name__ == "__main__":
    main()
