# Range-Verification

**Can a predicted object class explain the distance measured by a LiDAR sensor?**

The model combines appearance features with a distribution over range for each semantic class. It learns the distribution from neighboring angular cells. The target cell is held out so that its own return cannot supply the answer.

[Method](theory.md) · [Run the CPU example](#cpu-example) · [Training](#data-and-training) · [Evaluation](#evaluation) · [Results](results.md)

[![A real LiDAR return on a depth boundary. The orange cell is held out while 16 neighboring cells supply context.](figures/neighborhood.png)](results.md#one-scan-two-held-out-returns)

*The highlighted return sits on a depth boundary. In the right panel, the nearest cells lie around 12 m away, while one diagonal neighbor reaches 48 m. The predictor can see the green cells. It sees the orange measurement only when scoring the prediction. [Inspect this scan](results.md#one-scan-two-held-out-returns).*

## Method

A confident semantic prediction expresses a preference among known classes. The range model evaluates whether the measured return supports that interpretation.

1. **Feature evidence.** A LitePT-S encoder and point-detail network produce feature support for 19 semantic classes, with four appearance modes per class.
2. **Return prediction.** An independent angular-cell encoder forms neighboring context. Two cross-attention layers query 16 neighboring positions using a candidate class and target direction. Every return in the target cell is excluded before interactions between cells.
3. **Same-class agreement.** A three-component Student-t mixture predicts log range for each class. Feature support and normalized range density are multiplied within the same class. The class with the strongest joint support wins. If every class has weak support, the unknown score rises.

The joint classification objective directly trains the range branch to distinguish semantic explanations. Predictive likelihood and feature compactness objectives supply additional supervision. See the [method and evaluation notes](theory.md) for the equations, controls, and metric definitions.

<details>
<summary>Architecture and information flow</summary>

![Full-scan features and target-excluded range densities contribute evidence for the same semantic class.](figures/method.png)

The network diagram retains the original development name. It illustrates this angular-cell predictor. The input is a recorded STU scan. The density curves are schematic. [Figure sources](figures/ATTRIBUTION.md)

</details>

## CPU example

The range-prediction branch runs independently of the point-cloud backbone. This example uses a synthetic scan and an untrained network to demonstrate target-cell exclusion and density evaluation.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.4.6 torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.12.0+cpu.html
python -m examples.return_verification
```

The example changes all measurements in the target cell. The distribution parameters stay identical while the range evidence changes. With STU installed, run the same check on the two returns highlighted above.

```bash
python -m examples.return_verification --scan data/stu/train/206/velodyne/000224.bin --slot 67024
```

The [recorded results](results.md) include the scan identity, context geometry and population counts.

## Data and training

The implementation includes source pretraining, normal-scene adaptation, checkpoint selection, nine training variants, and paired evaluation. The data protocol uses the official nuScenes training split and normal STU sequence 206.

The public setup uses official dataset labels and nuScenes instance attributes. Optional point-level refinements can be supplied separately. [Data preparation](docs/data.md) describes the class mapping, directories, and external downloads.

Training uses Linux, a CUDA-capable GPU, and the LitePT sparse-convolution dependencies. The recorded environment uses Python 3.13 and PyTorch 2.12.0 with CUDA 13.0. Install the matching CUDA toolkit before building FlashAttention.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip packaging ninja wheel
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt --no-build-isolation -f https://data.pyg.org/whl/torch-2.12.0+cu130.html
python -m pip install --no-deps nuscenes-devkit==1.2.0
```

The reader imports the official scene splits from the nuScenes SDK. The SDK pins NumPy below 2, so the install above uses `--no-deps` for its split reader with the dependencies in [requirements.txt](requirements.txt). The backbone uses a pure-PyTorch PointROPE integration. CUDA package selection for other platforms follows the [LitePT setup](https://github.com/prs-eth/LitePT#preparation).

Follow [Data preparation](docs/data.md) to install both datasets and the official backbone. Then build the manifests and train one joint model.

```bash
python -m src.datasets.data nuscenes --nuscenes-root data/nuscenes --output results/data/background
python -m src.datasets.data val --data-root data/stu --output assets/val.json
python -m src.train --variant joint --seed 206 --stu-root data/stu --output results/train/joint-206
```

Add `--resume` to continue an interrupted run. The full suite trains nine variants with three seeds and evaluates each run.

```bash
python -m src.train --suite --stu-root data/stu --output results/train
```

Checkpoints record data identities, configuration, optimizer state, and random state. Selection uses normal development data. Data, pretrained weights, and experiment outputs are downloaded or generated locally.

## Evaluation

```bash
python -m src.evaluate validate --checkpoint results/train/joint-206/model.pt --manifest assets/val.json --output results/train/joint-206/val.json --record-points
```

Use the independently trained feature-only, joint and separate-objective models for paired evaluation.

```bash
python -m src.evaluate compare --semantic results/train/semantic-206/model.pt --joint results/train/joint-206/model.pt --separate results/train/separate-206/model.pt --manifest assets/val.json --output results/train/paired-206 --fixed-readouts --normal-fpr .001 .005 .01 .02 .05
```

Evaluation reports point-level AP, AUROC and FPR95 alongside recall at matched false-positive rates, paired semantic corrections and instance coverage. Exported point records preserve original return identities. Three-seed summaries use the arithmetic mean and sample standard deviation.

## Code map

| File | Role |
| --- | --- |
| `src/normal.py` | Angular context, class-conditioned Student-t mixtures, and density support |
| `src/model.py` | LitePT features, same-class evidence, objectives, and model variants |
| `src/datasets/data.py`, `src/datasets/nuscenes.py` | Original scan readers, class mappings, and scene partitions |
| `src/train.py` | Two-stage training, paired sampling, checkpoint selection, and resume |
| `src/evaluate.py` | Point metrics, paired comparisons, raw predictions, and timing |
| `tests/` | Target exclusion, density arithmetic, gradients, data identity, and evaluation |

With the full environment installed, the CPU test suite can run with CUDA hidden:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

## Acknowledgments and citation

The backbone builds on [LitePT](https://github.com/prs-eth/LitePT). Point-level anomaly evaluation uses [STU](https://github.com/kumuji/stu_dataset). Their licenses accompany the vendored code. The dataset and pretrained-model terms remain with their respective providers.

Original code is available under the [MIT License](LICENSE). Repository citation metadata is provided in [CITATION.cff](CITATION.cff).
