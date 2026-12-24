"""Inspect starting cell boundaries on matched crops of the phase images."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile as tf
from archive import ARMS, read_yaml
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
from scipy.spatial import Voronoi
from segment import segment
from skimage.segmentation import find_boundaries


def plot(cache, output):
    cfg = read_yaml("comparison.yaml")
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    px = cfg["pixel_um"]
    block = cfg["segmentation"]["block_px"]
    for row, arm in enumerate(ARMS):
        p = cache / "data" / arm / "island01"
        img = tf.imread(p / "c2_island01.tif", key=0)
        mask = tf.imread(p / "domain.tif", key=0) > 0
        cells, labels, region = segment(img, mask, cfg, cfg["segmentation"]["prominence_log"])
        yc, xc = np.array(np.nonzero(mask)).mean(axis=1).round().astype(int)
        extent = 140
        crop = np.s_[yc-extent:yc+extent, xc-extent:xc+extent]
        window = (xc-extent+.5, xc+extent+.5, yc+extent+.5, yc-extent+.5)
        lo, hi = np.percentile(img[crop], [1, 95])
        for col, ax in enumerate(axes[row]):
            ax.imshow(img[crop], extent=window, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(window[:2])
            ax.set_ylim(window[2:])
            if row == 0:
                ax.set_title(["Phase image", "Estimated boundaries", "Original disks", "Shared edges"][col],
                             fontsize=13, loc="left", pad=9)
            if col == 0:
                ax.set_ylabel(f"{arm.capitalize()} density", fontsize=14, labelpad=10)
        edges = np.zeros(img.shape, bool)
        edges[region] = find_boundaries(labels, mode="inner").repeat(block, 0).repeat(block, 1)
        axes[row, 1].imshow(np.ma.masked_equal(edges[crop], False), extent=window, cmap="autumn",
                            vmin=0, vmax=1, interpolation="nearest", alpha=.75)
        centers = cells[:, :2] / px
        distance = np.max(abs(centers - [xc, yc]), axis=1)
        for (x, y), a in zip(centers, cells[:, 2], strict=True):
            r = np.sqrt(a/np.pi) / px
            if max(abs(x-xc), abs(y-yc)) < extent+r:
                axes[row, 2].add_patch(Circle((x, y), r, fill=False, edgecolor="#ffb344", lw=1))
        vor = Voronoi(centers)
        radius_px = read_yaml("sheet.yaml")["finite_voronoi"]["radius_um"] / px
        if distance.min() > extent:
            raise ValueError("Crop contains no cells")
        lines = []
        for (i, j), (a, b) in zip(vor.ridge_points, vor.ridge_vertices, strict=True):
            if min(a, b) < 0:
                continue
            mid = (centers[i] + centers[j]) / 2
            span = radius_px**2 - np.sum((centers[i] - mid)**2)
            if span <= 0:
                continue
            direction = vor.vertices[b] - vor.vertices[a]
            direction /= np.linalg.norm(direction)
            start, stop = (vor.vertices[[a, b]] - mid) @ direction
            start, stop = max(start, -np.sqrt(span)), min(stop, np.sqrt(span))
            if stop > start:
                lines.append([mid + direction*start, mid + direction*stop])
        axes[row, 3].add_collection(LineCollection(lines, colors="#31e2d4", linewidths=1))
        ax = axes[row, 0]
        ax.plot([xc-125, xc-125+50/px], [yc+116]*2, lw=4, color="white")
        ax.text(xc-125, yc+104, "50 µm", color="white", fontsize=11, weight="bold")
    fig.subplots_adjust(left=.053, right=.99, top=.92, bottom=.08, wspace=.04, hspace=.04)
    fig.text(.053, .033, "Saraswathibhatla, Galles & Notbohm (2020)  ·  Figshare 12158757 and 12158784  ·  "
                          "Island 01, first frame, center crops. Same cell centers in the last two columns.", fontsize=11)
    fig.savefig(output, dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.cache, args.output)
