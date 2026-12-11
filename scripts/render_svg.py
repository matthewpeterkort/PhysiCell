#!/usr/bin/env python3
"""Render a cross-section from a PhysiCell MultiCellDS v2 snapshot."""

import argparse
import math
import os
from pathlib import Path
import struct
import xml.etree.ElementTree as ET


PALETTE = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#7851a9")


def mat_columns(path, minimum_rows, start=0, count=None):
    """Read columns from the little-endian, double-precision MAT v4 export."""
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError(f"{path}: incomplete MAT v4 header")
        mode, rows, columns, imaginary, name_size = struct.unpack("<5i", header)
        offset = 20 + name_size
        if mode != 0 or imaginary != 0 or rows < minimum_rows or columns < 0 or name_size < 1:
            raise ValueError(f"{path}: expected a real double-precision MAT v4 matrix")
        column = struct.Struct(f"<{rows}d")
        if offset + columns * column.size != os.fstat(stream.fileno()).st_size:
            raise ValueError(f"{path}: MAT v4 size does not match its header")
        stop = columns if count is None else start + count
        if not 0 <= start <= stop <= columns:
            raise ValueError(f"{path}: requested columns are outside the matrix")
        stream.seek(offset + start * column.size)
        for _ in range(start, stop):
            record = stream.read(column.size)
            if len(record) != column.size:
                raise ValueError(f"{path}: incomplete MAT v4 data")
            yield column.unpack(record)


def data_file(snapshot, node, tag):
    name = node.findtext(tag, "").strip()
    if not name:
        raise ValueError(f"{snapshot}: missing MAT filename at {tag}")
    return snapshot.parent / name


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {
        key.replace("_", "-"): f"{value:.12g}" if isinstance(value, float) else str(value)
        for key, value in attrs.items()
    })


def field_color(fraction):
    low = (240, 249, 246)
    high = (15, 88, 77)
    return "#" + "".join(f"{round(a + (b - a) * fraction):02x}" for a, b in zip(low, high))


def render_field(plot, snapshot, domain, mesh, substrate, z, bounds):
    variables = domain.findall("variables/variable")
    variable = next((item for item in variables if item.get("name") == substrate), None)
    if variable is None:
        names = ", ".join(item.attrib["name"] for item in variables)
        raise ValueError(f"unknown substrate {substrate!r}. Available substrates: {names}")
    row = 4 + int(variable.attrib["ID"])
    coordinates = [mesh.findtext(f"{axis}_coordinates", "").split() for axis in "xyz"]
    nx, ny = map(len, coordinates[:2])
    layers = list(map(float, coordinates[2]))
    if mesh.get("uniform") != "true" or not (nx and ny and layers):
        raise ValueError("a substrate overlay requires a uniform Cartesian mesh")
    layer = min(range(len(layers)), key=lambda i: abs(layers[i] - z))
    size = nx * ny
    columns = mat_columns(data_file(snapshot, domain, "data/filename"), row + 1, layer * size, size)
    values = [column[row] for column in columns]
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{substrate!r} has non-finite concentrations in this slice")
    low, high = min(values), max(values)
    width, height = (bounds[3] - bounds[0]) / nx, (bounds[4] - bounds[1]) / ny
    tiles = element(plot, "g", shape_rendering="crispEdges")
    for i, value in enumerate(values):
        fraction = (value - low) / (high - low) if high > low else 0.0
        element(tiles, "rect", x=(i % nx) * width, y=(ny - 1 - i // nx) * height,
                width=width, height=height, fill=field_color(fraction))
    units = variable.get("units", "")
    return f"{substrate} ({units}), voxel z = {layers[layer]:g}", low, high


def render(snapshot, z, substrate):
    root = ET.parse(snapshot).getroot()
    domain = root.find("microenvironment/domain")
    cells = root.find("cellular_information/cell_populations/cell_population/custom/simplified_data")
    if domain is None or cells is None or cells.get("data_version") != "2":
        raise ValueError("expected a PhysiCell MultiCellDS v2 snapshot with cell data")
    mesh = domain.find("mesh")
    if mesh is None or mesh.get("type") != "Cartesian":
        raise ValueError("expected a Cartesian mesh")
    bounds = tuple(map(float, mesh.findtext("bounding_box", "").split()))
    if len(bounds) != 6 or not all(map(math.isfinite, bounds)):
        raise ValueError("invalid mesh bounds")
    xmin, ymin, zmin, xmax, ymax, zmax = bounds
    if xmin >= xmax or ymin >= ymax or zmin > zmax:
        raise ValueError("invalid mesh bounds")
    z = (zmin + zmax) / 2 if z is None else z
    if not zmin <= z <= zmax:
        raise ValueError(f"z must be within the domain [{zmin:g}, {zmax:g}]")

    labels = {label.text: int(label.attrib["index"]) for label in cells.findall("labels/label")}
    position, radius, cell_type = (labels[name] for name in ("position", "radius", "cell_type"))
    if min(position, radius, cell_type) < 0:
        raise ValueError("invalid cell data row")
    names = {int(item.attrib["ID"]): item.text for item in cells.findall("cell_types/type")}
    colors = {kind: PALETTE[i % len(PALETTE)] for i, kind in enumerate(sorted(names))}

    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg")
    element(svg, "title").text = f"{snapshot.stem} cross-section"
    element(svg, "rect", width="100%", height="100%", fill="white")
    units = mesh.get("units", "")
    time = root.find("metadata/current_time")
    caption = [snapshot.stem, f"z = {z:g} {units}".rstrip()]
    if time is not None:
        caption.append(f"t = {float(time.text):g} {time.get('units', '')}".rstrip())
    text = element(svg, "g", fill="#20303a", font_family="sans-serif", font_size=14)
    element(text, "text", x=20, y=28, font_size=19).text = " · ".join(caption)

    width, height = xmax - xmin, ymax - ymin
    scale = min(940 / width, 700 / height)
    plot_width, plot_height = width * scale, height * scale
    plot = element(svg, "svg", x=20, y=44, width=plot_width, height=plot_height,
                   viewBox=f"0 0 {width:.12g} {height:.12g}", overflow="hidden")
    element(plot, "rect", width=width, height=height, fill="#f4f7fa")
    field = render_field(plot, snapshot, domain, mesh, substrate, z, bounds) if substrate else None
    visible = set()
    for record in mat_columns(data_file(snapshot, cells, "filename"), max(position + 2, radius, cell_type) + 1):
        x, y, center_z = record[position:position + 3]
        r = record[radius]
        if not all(map(math.isfinite, (x, y, center_z, r))) or r < 0:
            raise ValueError("invalid cell position or radius")
        distance = abs(center_z - z)
        if distance >= r:
            continue
        section_radius = math.sqrt((r - distance) * (r + distance))
        if x + section_radius <= xmin or x - section_radius >= xmax or y + section_radius <= ymin or y - section_radius >= ymax:
            continue
        kind = int(record[cell_type])
        visible.add(kind)
        element(plot, "circle", cx=x - xmin, cy=ymax - y, r=section_radius,
                fill=colors.get(kind, "#687782"), stroke="#20303a",
                stroke_width=0.65, vector_effect="non-scaling-stroke")
    element(plot, "rect", width=width, height=height, fill="none", stroke="#526371",
            stroke_width=1.5, vector_effect="non-scaling-stroke")

    y = 44 + plot_height + 23
    if field:
        description, low, high = field
        element(text, "text", x=20, y=y).text = description
        scale_bar = element(element(svg, "defs"), "linearGradient", id="concentration")
        element(scale_bar, "stop", offset="0%", stop_color=field_color(0.0))
        element(scale_bar, "stop", offset="100%", stop_color=field_color(float(high > low)))
        element(svg, "rect", x=20, y=y + 8, width=160, height=10, fill="url(#concentration)")
        element(text, "text", x=20, y=y + 35).text = f"{low:.4g}"
        element(text, "text", x=180, y=y + 35, text_anchor="end").text = f"{high:.4g}"
        y += 58
    for kind in sorted(visible):
        element(svg, "circle", cx=26, cy=y - 5, r=5, fill=colors.get(kind, "#687782"))
        element(text, "text", x=38, y=y).text = names.get(kind) or f"Cell type {kind}"
        y += 20
    if not visible:
        element(text, "text", x=20, y=y).text = "No cells intersect this slice."
        y += 20
    svg.set("width", str(max(480, math.ceil(plot_width + 40))))
    svg.set("height", str(math.ceil(y)))
    return ET.ElementTree(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="MultiCellDS snapshot XML")
    parser.add_argument("--z", type=float, help="slice height in mesh units (default: domain midpoint)")
    parser.add_argument("--substrate", help="overlay the nearest voxel layer for this substrate")
    parser.add_argument("-o", "--output", type=Path, help="new SVG file (default: beside the snapshot)")
    args = parser.parse_args()
    output = args.output if args.output is not None else args.snapshot.with_suffix(".svg")
    try:
        if output.suffix.lower() != ".svg":
            raise ValueError("output filename must end in .svg")
        tree = render(args.snapshot, args.z, args.substrate)
        with output.open("xb") as stream:
            tree.write(stream, encoding="utf-8", xml_declaration=True)
    except (OSError, ET.ParseError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
