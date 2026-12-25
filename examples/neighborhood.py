"""Project an STU scan and locate the withheld return in its surroundings."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from examples.return_verification import read_query
from src.normal import hypothesis_observation


def draw(scan, slot, output, dark=False):
    points, query = read_query(scan, slot)
    observation = hypothesis_observation(points)
    groups = observation["group"].numpy()
    target = groups[query]
    neighbors = observation["neighbors"][target].numpy()
    neighbors = neighbors[neighbors < len(observation["cells"])]
    if target in neighbors:
        raise ValueError("The context contains its own target")
    distance = np.linalg.norm(points[:, :3].astype(np.float64), axis=1)
    held_out = groups == target
    context = np.isin(groups, neighbors)
    means = np.bincount(groups, weights=distance) / np.bincount(groups)

    # Orthographic view only. The prediction uses the original sensor angles.
    azimuth, tilt = np.deg2rad([-35, 16])
    x, y, z = points[:, :3].T
    u = x * np.cos(azimuth) + y * np.sin(azimuth)
    d = -x * np.sin(azimuth) + y * np.cos(azimuth)
    v = d * np.sin(tilt) + z * np.cos(tilt)
    u = u - (u[query] - 8.0)
    v = v - (v[query] - 0.15)

    # Fade distant points and the edges of the display window. Each dot
    # corresponds to one actual return. The marker locates the original file slot.
    width = 51
    aspect = 1644 / 460
    height = width / aspect
    margin = np.minimum(width / 2 - np.abs(u), height / 2 - np.abs(v))
    visible = (margin > 0) & (distance <= 55)
    fade = np.clip(margin[visible] / 3.2, 0, 1)
    opacity = np.clip((z[visible] + 2.2) * 0.09 + 0.12, 0.11, 0.56)
    ink = [0.83, 0.89, 0.96, 1.0] if dark else [0.075, 0.118, 0.165, 1.0]
    color = np.tile(ink, (visible.sum(), 1))
    color[:, 3] = opacity * fade * np.clip(1.4 - distance[visible] / 46, 0.2, 1)

    background = "#141b24" if dark else "#f6f7f9"
    fig = Figure(figsize=(12.33, 3.45), facecolor=background)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=background)
    ax.set(xlim=(-width / 2, width / 2), ylim=(-height / 2, height / 2), aspect="equal")
    ax.set_axis_off()
    ax.scatter(u[visible], v[visible], s=0.58, c=color, linewidths=0)
    ax.scatter(u[query], v[query], s=530, color=background, alpha=0.42, linewidths=0)
    ax.scatter(u[query], v[query], s=185, color="#1a75ff", edgecolors="white", linewidths=2.5)
    fig.savefig(output, dpi=200, facecolor=background)

    print(
        f"Slot {slot}: {held_out.sum()} held out, {len(neighbors)} occupied neighbors, "
        f"{context.sum()} context returns, target mean {means[target]:.3f} m"
    )
    if len(neighbors):
        print(f"Neighboring cell means: {means[neighbors].min():.3f}–{means[neighbors].max():.3f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("--slot", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dark", action="store_true", help="Use the dark background palette")
    args = parser.parse_args()
    draw(args.scan, args.slot, args.output, args.dark)
