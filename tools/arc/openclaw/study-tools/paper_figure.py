"""Inspect PDF figures and measure ink against explicitly calibrated axes."""

import argparse
import hashlib
import json
import math
import os
import sys
from contextlib import closing
from itertools import groupby
from pathlib import Path

RUNTIME = Path("/sandbox/.openclaw/paper-runtime")
DPI = 300
INK = 128


def render(path, number):
    import pypdfium2 as pdf

    with path.open("rb") as stream:
        data = stream.read(32 * 1024**2 + 1)
    if len(data) > 32 * 1024**2 or not data.startswith(b"%PDF-"):
        raise ValueError("Expected a PDF no larger than 32 MiB")
    with pdf.PdfDocument(data) as document:
        if not 1 <= number <= len(document):
            raise ValueError("Page number is outside the PDF")
        with closing(document[number - 1]) as page:
            width, height = page.get_size()
            if not (0 < width <= 1200 and 0 < height <= 1200):
                raise ValueError("Page outside the 1200 pt render limit")
            with closing(page.render(scale=DPI / 72, grayscale=True)) as bitmap:
                return bitmap.to_pil().copy(), hashlib.sha256(data).hexdigest()


def inspect(image, crop):
    import tesserocr
    from PIL import Image

    left, top, right, bottom = crop
    width, height = image.size
    columns = min(width, 88)
    rows = min(height, max(1, round(0.52 * columns * height / width)), 70)
    small = image.point(lambda value: 255 if value < INK else 0)
    density = small.resize((columns, rows), Image.Resampling.BOX)
    palette = " .:+#"
    grid = [
        "".join(palette[min(4, density.getpixel((x, y)) // 26)] for x in range(columns))
        for y in range(rows)
    ]
    os.environ["OMP_THREAD_LIMIT"] = "1"
    with tesserocr.PyTessBaseAPI(path=str(RUNTIME / "tessdata"), lang="eng",
                                psm=tesserocr.PSM.SPARSE_TEXT) as ocr:
        ocr.SetImage(image)
        ocr.Recognize()
        iterator = ocr.GetIterator()
        level = tesserocr.RIL.WORD
        words = []
        if iterator:
            while True:
                box = iterator.BoundingBox(level)
                term = iterator.GetUTF8Text(level) if box else None
                if box and term and term.strip():
                    x0, y0, x1, y1 = box
                    words.append({"text": term.strip(), "confidence": round(iterator.Confidence(level), 1),
                                  "box": [left + x0, top + y0, left + x1, top + y1]})
                if not iterator.Next(level):
                    break
    return {
        "grid": grid,
        "grid_cell_pixels": [(right - left) / columns, (bottom - top) / rows],
        "ocr_words": words[:600],
        "ocr_truncated": len(words) > 600,
    }


def axis(ticks, low, high, logarithmic):
    pixel0, value0, pixel1, value1 = ticks
    if (not all(math.isfinite(v) for v in ticks) or not low <= pixel0 < high
            or not low <= pixel1 < high or pixel0 == pixel1 or value0 == value1):
        raise ValueError("Specify two distinct, finite ticks inside the crop on each axis")
    if logarithmic:
        if min(value0, value1) <= 0:
            raise ValueError("Logarithmic tick values must be positive")
        value0, value1 = math.log10(value0), math.log10(value1)
    from_pixel = (value1 - value0) / (pixel1 - pixel0)
    return pixel0, value0, from_pixel


def markers(image, crop):
    """Locate small connected ink regions in a cropped scatter plot."""
    left, top, _, _ = crop
    width, height = image.size
    if width * height > 2_000_000:
        raise ValueError("Marker detection needs a tight plot crop")
    ink = {(x, y) for y in range(height) for x in range(width) if image.getpixel((x, y)) < INK}
    candidates = []
    while ink:
        point = ink.pop()
        component = [point]
        for x, y in component:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    neighbor = (x + dx, y + dy)
                    if neighbor in ink:
                        ink.remove(neighbor)
                        component.append(neighbor)
        if len(component) < 3:
            continue
        x_values, y_values = zip(*component)
        x0, x1 = min(x_values), max(x_values)
        y0, y1 = min(y_values), max(y_values)
        if x1 - x0 >= 18 or y1 - y0 >= 18:
            continue
        candidates.append({"pixels": [left + x0, top + y0, left + x1, top + y1],
                           "ink_pixels": len(component)})
        if len(candidates) > 1200:
            raise ValueError("Too many marker candidates; crop or split the plot")
    return sorted(candidates, key=lambda mark: mark["pixels"])


def measure(image, crop, args):
    left, top, right, bottom = crop
    x0, vx, dx = axis(args.x_axis, left, right, args.log_x)
    y0, vy, dy = axis(args.y_axis, top, bottom, args.log_y)
    pixels = image.load()
    samples = []
    if args.markers:
        points = markers(image, crop)
        for point in points:
            left_edge, top_edge, right_edge, bottom_edge = point["pixels"]
            x = (left_edge + right_edge) / 2
            y = (top_edge + bottom_edge) / 2
            if not (min(args.x_axis[0::2]) <= x <= max(args.x_axis[0::2])
                    and min(args.y_axis[0::2]) <= y <= max(args.y_axis[0::2])):
                continue
            vx_at, vy_at = vx + (x - x0) * dx, vy + (y - y0) * dy
            samples.append({**point, "x": 10**vx_at if args.log_x else vx_at,
                            "y": 10**vy_at if args.log_y else vy_at})
    for value in args.at or ():
        if not math.isfinite(value) or (args.log_x and value <= 0):
            raise ValueError("Invalid x sample value")
        scaled = math.log10(value) if args.log_x else value
        if not min(args.x_axis[1::2]) <= value <= max(args.x_axis[1::2]):
            raise ValueError("Sample values must lie between the x calibration ticks")
        x = round(x0 + (scaled - vx) / dx)
        if not left <= x < right:
            raise ValueError("Sample column falls outside the crop")
        columns = range(max(left, x - 1), min(right, x + 2))
        ink_rows = (sum(pixels[column - left, row - top] < INK for column in columns) * 2 >= len(columns)
                    for row in range(top, bottom))
        bands = []
        row = top
        for ink, segment in groupby(ink_rows):
            end = row + sum(1 for _ in segment)
            if ink:
                middle = (row + end - 1) / 2
                scaled_y = vy + (middle - y0) * dy
                if min(args.y_axis[0::2]) <= middle <= max(args.y_axis[0::2]):
                    bands.append({"pixels": [row, end - 1], "y": 10**scaled_y if args.log_y else scaled_y})
            row = end
        samples.append({"x": value, "page_pixel_x": x, "candidate_bands": bands})
    return {"calibration": {"x_ticks": args.x_axis, "y_ticks": args.y_axis,
                            "log_x": args.log_x, "log_y": args.log_y},
            "samples": samples, "status": "unassigned ink; verify series and axes on the source"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("page", type=int, help="One-based PDF page number")
    parser.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--png", type=Path, help="Save the raw page or crop for inspection")
    parser.add_argument("--x-axis", type=float, nargs=4, metavar=("PX0", "VALUE0", "PX1", "VALUE1"))
    parser.add_argument("--y-axis", type=float, nargs=4, metavar=("PY0", "VALUE0", "PY1", "VALUE1"))
    parser.add_argument("--log-x", action="store_true")
    parser.add_argument("--log-y", action="store_true")
    parser.add_argument("--markers", action="store_true", help="Locate disconnected marks in a scatter plot")
    parser.add_argument("--at", type=float, nargs="+", help="X values to sample, up to 40")
    args = parser.parse_args()
    measuring = args.at or args.markers
    if (measuring or args.x_axis or args.y_axis or args.log_x or args.log_y) and (
            not measuring or not args.x_axis or not args.y_axis or not args.crop):
        parser.error("Measurement requires a plot crop, both axis calibrations and --at or --markers")
    if args.at and (args.markers or len(args.at) > 40):
        parser.error("Choose --markers or up to 40 x samples")

    try:
        sys.path.insert(0, str(RUNTIME))
        page, digest = render(args.pdf, args.page)
        width, height = page.size
        crop = args.crop or [0, 0, width, height]
        left, top, right, bottom = crop
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("Crop must fit within the rendered page")
        image = page.crop(crop)
        result = measure(image, crop, args) if measuring else inspect(image, crop)
        if args.png:
            with args.png.open("xb") as stream:
                image.save(stream, format="PNG")
        print(json.dumps({"pdf_sha256": digest, "page": args.page, "dpi": DPI,
                          "page_pixels": [width, height], "crop": crop, **result}, allow_nan=False))
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
