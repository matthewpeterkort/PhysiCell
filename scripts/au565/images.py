"""Check AU565 first-frame reporter measurements on the twelve vehicle fields in IDR 0119."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from physicell.microscopy import Reporter
from physicell.study_profiles import fingerprint
from PIL import Image
from scipy import ndimage


def nuclear_mask(red):
    # Otsu threshold on the independent nuclear channel, before reading the reporter.
    histogram = np.bincount(red.ravel()).astype(float)
    levels = np.arange(len(histogram))
    left = np.cumsum(histogram)
    weight = left * (red.size - left)
    difference = np.cumsum(histogram * levels) * red.size - (histogram @ levels) * left
    score = np.divide(difference**2, weight, out=np.zeros_like(weight), where=weight > 0)
    return red > np.argmax(score)


def ratios(red, green, reporter, area, masks):
    if green.shape != red.shape or red.ndim != 2:
        raise ValueError("Use aligned single-channel nuclear and GFP images")
    keep = np.ones(red.shape, bool)
    if masks is None:
        nuclei = nuclear_mask(red)
    else:
        if masks.shape != red.shape:
            raise ValueError("The label image must have the same shape as the reporter")
        nuclei, keep = masks == 1, masks == 2
    labels, _ = ndimage.label(nuclei, structure=np.ones((3, 3), bool))
    yy, xx = np.ogrid[-5:6, -5:6]
    footprint = xx**2 + yy**2 <= 25
    for cell, (y, x) in enumerate(ndimage.find_objects(labels), 1):
        if min(y.start, x.start, red.shape[0]-y.stop, red.shape[1]-x.stop) < 5:
            continue
        bounds = (slice(y.start-5, y.stop+5), slice(x.start-5, x.stop+5))
        nucleus = labels[bounds] == cell
        if not area[0] <= nucleus.sum() <= area[1]:
            continue
        ring = ndimage.binary_dilation(nucleus, structure=footprint) & ~nuclei[bounds] & keep[bounds]
        reading = reporter.image(green[bounds], nucleus, ring)
        yield dict(cell=cell, area_px=nucleus.sum(), ring_px=ring.sum(), nuclear=reading["nuclear"].item(),
                   ring=reading["ring"].item(), ratio=reading["ratio"].item())


def threshold_sensitivity(data, thresholds):
    """Summarize classified nuclei at each explicitly supplied diagnostic cutoff."""
    rows = []
    for threshold in thresholds:
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Thresholds must be positive and finite")
        for plate, group in data.groupby("plate", sort=True):
            valid = group["ratio"].dropna()
            rows.append(dict(plate=plate, threshold=threshold, nuclei=len(group), valid=len(valid),
                             sg2_fraction=(valid < threshold).mean() if len(valid) else np.nan))
    return pd.DataFrame(rows, columns=["plate", "threshold", "nuclei", "valid", "sg2_fraction"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Flat directory of first-image R/G TIFF pairs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--mask-dir", type=Path, help="Same red filenames, 1 for nuclear and 2 for usable ring pixels")
    parser.add_argument("--area-px", type=int, nargs=2, required=True, metavar=("MIN", "MAX"))
    parser.add_argument("--threshold", type=float, required=True, help="Diagnostic nuclear/ring cutoff")
    parser.add_argument("--threshold-sweep", type=float, nargs="+", help="Additional diagnostic cutoffs")
    args = parser.parse_args()
    thresholds = [args.threshold, *(args.threshold_sweep or [])]
    if (not 0 < args.area_px[0] <= args.area_px[1]
            or any(not np.isfinite(t) or t <= 0 for t in thresholds)):
        parser.error("Use a positive area range and threshold")
    reporter = Reporter(ratio="nuclear/ring", nuclear_background=0, ring_background=0)
    rows, inputs = [], []
    for plate in ("AU00601", "AU00701", "AU00801"):
        for field in (1, 2, 3, 4):
            r, g = [args.images / f"{plate}_{channel}_A3_{field}_00d00h00m.tif" for channel in "RG"]
            mask = args.mask_dir / r.name if args.mask_dir else None
            labels = np.asarray(Image.open(mask)) if mask else None
            inputs.append(dict(plate=plate, field=field, red=fingerprint(r), green=fingerprint(g),
                               mask=fingerprint(mask) if mask else "Otsu, raw ring", threshold=args.threshold,
                               min_px=args.area_px[0], max_px=args.area_px[1]))
            with Image.open(r) as red, Image.open(g) as green:
                cells = ratios(np.asarray(red), np.asarray(green), reporter, args.area_px, labels)
                rows.extend(dict(plate=plate, field=field, **row) for row in cells)
    data = pd.DataFrame(rows)
    data["sg2"] = (data.ratio < args.threshold).where(data.ratio.notna())
    summary = data.groupby(["plate", "field"]).agg(nuclei=("cell", "size"), valid=("ratio", "count"),
                                                   median_ratio=("ratio", "median"), sg2=("sg2", "mean"))
    args.output.mkdir(parents=True)
    data.to_csv(args.output / "nuclei.csv", index=False)
    pd.DataFrame(inputs).join(summary, on=["plate", "field"]).to_csv(args.output / "fields.csv", index=False)
    if args.threshold_sweep:
        threshold_sensitivity(data, thresholds).to_csv(args.output / "threshold-sensitivity.csv", index=False)
    print(summary)


if __name__ == "__main__":
    main()
