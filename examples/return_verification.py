"""Demonstrate target-cell exclusion with the actual SERVE range branch on CPU."""

from copy import deepcopy
import math

import numpy as np
import torch

from src.normal import SemanticHypotheses, geometry_energy, hypothesis_observation


def main():
    torch.manual_seed(206)
    torch.set_num_threads(1)
    azimuth, elevation = np.meshgrid(np.arange(-9.7, 10., .7), np.arange(-8.3, 3., .8))
    azimuth, elevation = np.deg2rad(azimuth.ravel()), np.deg2rad(elevation.ravel())
    rays = np.column_stack((np.cos(elevation) * np.cos(azimuth),
                            np.cos(elevation) * np.sin(azimuth), np.sin(elevation)))
    ranges = np.linspace(8., 24., len(rays))
    scan = np.column_stack((rays * ranges[:, None], np.full(len(rays), .4))).astype(np.float32)
    observed = hypothesis_observation(scan)
    selected = torch.tensor([len(scan) // 2])
    target = observed["group"] == observed["group"][selected].item()
    changed = deepcopy(observed)
    # Modify every return in the withheld cell while keeping its angular identity.
    changed["features"][target, :3] *= 1.4
    changed["features"][target, 3] = .9
    changed["log_distance"][target] += math.log(1.4)
    model = SemanticHypotheses().eval()
    with torch.no_grad():
        before, after = model(observed, selected), model(changed, selected)
    for field in ("mean", "scale", "weight"):
        torch.testing.assert_close(before[field], after[field], atol=0, rtol=0)
    energy_before, energy_after = geometry_energy(before), geometry_energy(after)
    assert not torch.equal(energy_before, energy_after)
    print(f"Synthetic scan: {len(scan)} returns; {int(target.sum())} in target cell")
    print("Predicted means, scales, and mixture weights: unchanged")
    print("Range evidence: changes when the measured target range changes")
    print(f"Energy difference, averaged over 19 classes: {(energy_after-energy_before).mean().item():.6f}")
    print("The network is untrained; this example checks the computation.")


if __name__ == "__main__":
    main()
