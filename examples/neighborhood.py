"""Draw measured ranges and the exact angular context consumed by the range branch."""

import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.patches import Circle, ConnectionPatch, Rectangle
import numpy as np

from examples.return_verification import read_query
from src.normal import hypothesis_observation


def draw(scan, slot, output):
    points, query = read_query(scan, slot)
    observation = hypothesis_observation(points)
    groups = observation["group"].numpy()
    cells = observation["cells"].numpy()
    target = groups[query]
    neighbors = observation["neighbors"][target].numpy()
    neighbors = neighbors[neighbors < len(cells)]
    assert target not in neighbors

    # A virtual camera behind and above the sensor shows the scene in perspective.
    # Angular neighbors below always refer to the physical sensor origin.
    distance = np.linalg.norm(points[:, :3].astype(np.float64), axis=1)
    depth = points[:, 0] + 5
    view = (depth > 4) & (distance >= 2.5) & (distance <= 50)
    x = -points[:, 1] / depth.clip(min=1)
    y = (points[:, 2] - 1.7) / depth.clip(min=1)
    cx, cy = x[query], y[query]
    context = np.isin(groups, neighbors)
    center = groups == target
    # Average only for labeling. The network encodes the individual returns.
    mean = np.bincount(groups, weights=distance) / np.bincount(groups)

    navy, ink, gold, aqua = "#0b1d30", "#e7f1f9", "#ffb054", "#4fd6c1"
    fig = Figure(figsize=(12, 3.84), facecolor=navy)
    main = fig.add_axes([0.024, 0.14, 0.638, 0.741], facecolor=navy)
    grid = fig.add_axes([0.705, 0.14, 0.268, 0.741], facecolor=navy)
    main.set(xlim=(cx - 0.52, cx + 0.98), ylim=(cy - 0.32, cy + 0.24))
    main.set_aspect("equal")
    main.set_axis_off()
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "heights", ["#6487b3", "#6baac9", "#52dbcc", "#89ecd0", "#e2edbd"]
    )
    main.scatter(
        x[view],
        y[view],
        c=points[view, 2],
        s=1.2,
        cmap=cmap,
        vmin=-2.3,
        vmax=3.5,
        linewidths=0,
        alpha=0.90,
        clip_on=True,
    )
    radius = 0.044
    main.add_patch(Circle((cx, cy), radius, ec=ink, fc="none", lw=1.3))
    main.scatter(x[center], y[center], c=gold, s=16, linewidths=0.45, edgecolors=navy)
    grid.set(xlim=(-3.55, 3.55), ylim=(-3.55, 3.55), aspect="equal")
    grid.set_axis_off()
    for edge in (-1, 1):
        fig.add_artist(
            ConnectionPatch(
                (cx, cy + radius * edge),
                (-3.5, 3.5 * edge),
                "data",
                "data",
                axesA=main,
                axesB=grid,
                color=ink,
                lw=0.7,
                alpha=0.62,
            )
        )
    for i in range(-3, 4):
        for j in range(-3, 4):
            grid.add_patch(Rectangle((i - 0.48, j - 0.48), 0.96, 0.96, fc="#112b43", ec="#1d3b55", lw=0.55))
    for k in [target, *neighbors]:
        i = int((cells[target] % 720 - cells[k] % 720 + 360) % 720 - 360)
        j = int(cells[k] // 720 - cells[target] // 720)
        color = gold if k == target else aqua
        grid.add_patch(
            Rectangle(
                (i - 0.48, j - 0.48),
                0.96,
                0.96,
                fc="#503923" if k == target else "#114047",
                ec=color,
                lw=1.2,
            )
        )
        grid.text(i, j, f"{mean[k]:.1f}", color=color, fontsize=12, ha="center", va="center", weight="bold")
    fig.text(0.027, 0.925, "LiDAR returns", color=ink, fontsize=17, weight="bold")
    fig.text(0.839, 0.925, "Mean range per cell (m)", color=ink, fontsize=15, ha="center", weight="bold")
    fig.text(0.027, 0.05, "Color indicates height", color=ink, fontsize=13)
    fig.text(0.748, 0.05, "Held out", color=gold, fontsize=14, weight="bold")
    fig.text(0.86, 0.05, "Context", color=aqua, fontsize=14, weight="bold")
    fig.savefig(output, dpi=180, facecolor=navy)
    print(
        f"Slot {slot}: {int(center.sum())} held out, {len(neighbors)} occupied neighbors, "
        f"{int(context.sum())} context returns, target mean {mean[target]:.3f} m"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("--slot", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, help="Optional TrueType font for the labels")
    args = parser.parse_args()
    if args.font:
        font_manager.fontManager.addfont(args.font)
        mpl.rcParams["font.family"] = font_manager.FontProperties(fname=args.font).get_name()
    draw(args.scan, args.slot, args.output)
