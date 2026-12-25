"""Demonstrate target-cell exclusion with the range branch on CPU."""

import argparse
from copy import deepcopy
import math
from pathlib import Path

import numpy as np
import torch

from src.normal import SemanticHypotheses, geometry_energy, hypothesis_observation


def synthetic_scan():
    azimuth, elevation = np.meshgrid(np.arange(-9.7, 10.0, 0.7), np.arange(-8.3, 3.0, 0.8))
    azimuth, elevation = np.deg2rad(azimuth.ravel()), np.deg2rad(elevation.ravel())
    rays = np.column_stack(
        (np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation))
    )
    ranges = np.linspace(8.0, 24.0, len(rays))
    scan = np.column_stack((rays * ranges[:, None], np.full(len(rays), 0.4))).astype(np.float32)
    return scan, len(scan) // 2


def read_query(path, slot):
    """Map an original zero-based XYZI file slot to its compact return index."""
    if path.stat().st_size % 16:
        raise ValueError("Expected complete little-endian float32 XYZI records")
    points = np.fromfile(path, dtype="<f4").reshape(-1, 4)
    valid = np.any(points[:, :3] != 0, axis=1)
    if not 0 <= slot < len(points) or not valid[slot]:
        raise ValueError("The selected slot must contain a measured return")
    return points[valid], int(valid[:slot].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=Path, help="STU XYZI .bin file")
    parser.add_argument("--slot", type=int, help="Original zero-based slot in the scan")
    args = parser.parse_args()
    if (args.scan is None) != (args.slot is None):
        parser.error("Supply both --scan and --slot, or neither")
    torch.manual_seed(206)
    torch.set_num_threads(1)
    scan, query = read_query(args.scan, args.slot) if args.scan else synthetic_scan()
    observed = hypothesis_observation(scan)
    selected = torch.tensor([query])
    group = observed["group"][query]
    neighbors = observed["neighbors"][group]
    if (neighbors == group).any() or (neighbors == len(observed["cells"])).all():
        raise ValueError("Select a cell with observed context and no self-reference")

    target = observed["group"] == observed["group"][selected].item()
    changed = deepcopy(observed)
    # Modify every return in the withheld cell while keeping its angular identity.
    changed["features"][target, :3] *= 1.4
    changed["features"][target, 3] = 0.9
    changed["log_distance"][target] += math.log(1.4)
    model = SemanticHypotheses().eval()
    with torch.no_grad():
        before, after = model(observed, selected), model(changed, selected)
    for field in ("mean", "scale", "weight"):
        torch.testing.assert_close(before[field], after[field], atol=0, rtol=0)
    energy_before, energy_after = geometry_energy(before), geometry_energy(after)
    assert not torch.equal(energy_before, energy_after)
    name = f"{args.scan.name}, slot {args.slot}" if args.scan else "Synthetic scan"
    print(f"{name}: {len(scan)} returns, {int(target.sum())} in target cell")
    print("Predicted means, scales, and mixture weights: unchanged")
    print("Range evidence: changes when the measured target range changes")
    print(
        f"Energy difference, averaged over 19 classes: {(energy_after - energy_before).mean().item():.6f}"
    )
    print("This computation uses an untrained network.")


if __name__ == "__main__":
    main()
