# What the range predictor can see

[Overview](README.md) · [Method](theory.md) · [Code for these checks](https://github.com/JasonGao1010/Range-Verification/tree/ea35c0d8e0ed37a972a44a6a2ef525c5791a0e79)

## One scan, two held-out returns

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/neighborhood-dark.png">
  <img src="figures/neighborhood.png" alt="A blue dot locates the query at a depth boundary.">
</picture>
</p>

STU training sequence 206, frame 224, slot 67024 (zero-based). The scan contains 128,389 measured returns in 131,072 slots. The two returns in the center cell average **12.58 m**. The 16 neighboring cells supply 33 returns. One diagonal cell averages **48.3 m**, although most nearby cells lie at 11–13 m. Predicting a single smooth surface here would risk combining different depths.

The blue marker locates the query in an orthographic projection. The model works in sensor coordinates. Each angular cell spans 0.5° in azimuth and elevation. The predictor reads cells one or three steps away along eight directions, encoding the individual returns. The distances above summarize those measurements.

### Reproduce the figure and the exclusion test

Use the [full environment](README.md#data-and-training) for the plot. The exclusion test also runs in the smaller [CPU environment](README.md#cpu-example).

```bash
scan=data/stu/train/206/velodyne/000224.bin
python -m examples.neighborhood "$scan" --slot 67024 --output neighborhood.png
python -m examples.neighborhood "$scan" --slot 67024 --dark --output neighborhood-dark.png
python -m examples.return_verification --scan "$scan" --slot 67024
```

The [test](examples/return_verification.py) fixes the random seed at 206, initializes the range network once and evaluates it twice. The second pass multiplies both target ranges by 1.4 and sets their intensities to 0.9. The angular coordinates and all context measurements stay fixed.

| Quantity compared across passes | Observation |
| --- | --- |
| Predicted means, scales and mixture weights | Exactly equal for every component and class |
| Mean change in energy across 19 classes | −0.730838 in the CPU run |

This intervention tests the information available at prediction time. The measurement can change its own likelihood only after the model has predicted the distribution. The sign of the energy change has no accuracy interpretation with an untrained network. The [experiment design](theory.md#experimental-comparisons) distinguishes this check from comparisons between trained variants.

## Validation population

The STU reader was run on a scan archive spanning 19 sequences. The accompanying labels cover additional frames. The explicit flag below retains every available scan and looks up its label by name. A missing label stops the run.

```bash
python -m src.datasets.data val --data-root data/stu --workers 2 \
  --allow-extra-labels --output assets/val.json
```

| Stage | Count |
| --- | ---: |
| Matched scan and label pairs | 1,965 |
| Scans with at least five eligible anomalous returns | 1,960 |
| Eligible normal returns | 193,792,470 |
| Eligible anomalous returns | 87,499 |
| Total evaluated returns | 193,879,969 |

The mask keeps labeled returns at 2.5–50 m inclusive. Counts agree with an explicitly paired file tree, including all frame identities, scan and label digests, original slot counts and point masks. A different scan archive can have a different population. Compare populations before comparing metrics.

## nuScenes split check

The [source reader](src/datasets/nuscenes.py) matched all 34,149 trainval keyframes to lidarseg metadata. The official training split covers 28,130 keyframes in 700 scenes and 50 logs. The validation split covers 6,019 keyframes in 150 scenes and 18 disjoint logs. This check uses metadata. Training requires the corresponding point clouds and masks for both splits.
