# SERVE

### Semantic Evidence from Return Verification for LiDAR Segmentation

**Jinze Gao · Jie Ma**

SERVE asks whether a semantic class can explain both what a LiDAR point looks like and where its return is measured. It combines feature support with a class-conditioned range distribution to produce a semantic label and an unknown-object score from one scan.

[Method](#method) · [CPU example](#cpu-example) · [Data and training](#data-and-training) · [Evaluation](#evaluation)

![SERVE architecture: full-scan feature evidence and target-excluded range prediction meet in a same-class decision.](figures/method.png)

*The feature branch reads the complete scan. The range branch predicts from neighboring angular cells; the measured target range enters after prediction. The point cloud is a recorded STU scan, and the density curves illustrate the computation. [Figure attribution](figures/ATTRIBUTION.md).*

## Method

A confident semantic prediction expresses a preference among known classes. SERVE additionally evaluates whether the measured return supports that interpretation.

1. **Feature evidence.** A LitePT-S encoder and point-detail network produce feature support for 19 semantic classes, with four appearance modes per class.
2. **Return prediction.** An independent angular-cell encoder forms neighboring context. Two cross-attention layers query 16 neighboring positions using a candidate class and target direction. Every return in the target cell is excluded before interactions between cells.
3. **Same-class agreement.** A three-component Student-t mixture predicts log range for each class. Feature support and normalized range density are multiplied within the same class. Maximum joint support determines the semantic prediction; weak maximum support raises the unknown score.

The joint classification objective directly trains the range branch to distinguish semantic explanations. Predictive likelihood and feature compactness objectives supply additional supervision. See the [method and evaluation notes](docs/method.md) for the equations, controls, and metric definitions.

## CPU example

The range-prediction branch runs independently of the point-cloud backbone. This example uses a synthetic scan and an untrained network to demonstrate target-cell exclusion and density evaluation.

```bash
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.4.6 torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.12.0+cpu.html
python -m examples.return_verification
```

It changes the target cell's measurements, checks that predicted distribution parameters stay identical, and evaluates how the changed measurement affects range evidence.

## Data and training

The implementation includes source pretraining, normal-scene adaptation, checkpoint selection, nine training variants, and paired evaluation. The data protocol uses **28,130 nuScenes training scans** and **449 normal STU adaptation scans**.

The public setup uses official dataset labels and nuScenes instance attributes. Optional point-level refinements can be supplied separately. [Data preparation](docs/data.md) describes the class mapping, directories, and external downloads.

Training uses Linux, a CUDA-capable GPU, and the LitePT sparse-convolution dependencies. The recorded environment uses Python 3.13 and PyTorch 2.12.0 with CUDA 13.0. Install the matching CUDA toolkit before building FlashAttention.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip packaging ninja wheel
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt --no-build-isolation -f https://data.pyg.org/whl/torch-2.12.0+cu130.html
python -m pip install --no-deps nuscenes-devkit==1.2.0
```

The nuScenes SDK is used for its official scene splits; its optional application dependencies are unnecessary for this reader. The backbone uses a pure-PyTorch PointROPE integration. CUDA package selection for other platforms follows the [LitePT setup](https://github.com/prs-eth/LitePT#preparation).

After preparing the datasets and downloading the official backbone as described in [Data preparation](docs/data.md):

```bash
python -m src.data nuscenes --nuscenes-root data/nuscenes --output results/data/background
python -m src.data val --data-root data/stu --output assets/val.json
python -m src.train --variant joint --seed 206 --stu-root data/stu --output results/train/joint-206
```

Add `--resume` to continue an interrupted run. To execute all nine variants, three seeds, and their evaluations:

```bash
python -m src.train --suite --stu-root data/stu --output results/train
```

Checkpoints record data identities, configuration, optimizer state, and random state. Selection uses normal development data. Data, pretrained weights, and experiment outputs are downloaded or generated locally.

## Evaluation

```bash
python -m src.evaluate validate --checkpoint results/train/joint-206/model.pt --manifest assets/val.json --output results/train/joint-206/val.json --record-points
```

Once the independently trained feature-only, joint, and separate-objectives models are available:

```bash
python -m src.evaluate compare --semantic results/train/semantic-206/model.pt --joint results/train/joint-206/model.pt --separate results/train/separate-206/model.pt --manifest assets/val.json --output results/train/paired-206 --fixed-readouts --normal-fpr .001 .005 .01 .02 .05
```

Evaluation reports point-level AP, AUROC, and FPR95; unknown-point recall at matched normal false-positive rates; paired semantic corrections; and instance coverage. Exported point records preserve original return identities. Three-seed summaries use the arithmetic mean and sample standard deviation.

## Code map

| File | Role |
| --- | --- |
| `src/normal.py` | Angular context, class-conditioned Student-t mixtures, and density support |
| `src/model.py` | LitePT features, same-class evidence, objectives, and model variants |
| `src/data.py`, `src/nuscenes.py` | Original scan readers, class mappings, and scene partitions |
| `src/train.py` | Two-stage training, paired sampling, checkpoint selection, and resume |
| `src/evaluate.py` | Point metrics, paired comparisons, raw predictions, and timing |
| `tests/` | Target exclusion, density arithmetic, gradients, data identity, and evaluation |

With the full environment installed, the CPU test suite can run with CUDA hidden:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

## Acknowledgments and citation

The backbone builds on [LitePT](https://github.com/prs-eth/LitePT); point-level anomaly evaluation uses [STU](https://github.com/kumuji/stu_dataset). Their licenses accompany the vendored code. The dataset and pretrained-model terms remain with their respective providers.

Original code is available under the [MIT License](LICENSE). Repository citation metadata is provided in [CITATION.cff](CITATION.cff).
