# Method and evaluation

## Same-class evidence

For point $i$ and class $c$, let $a_{ic}$ be feature support and $p_{ic}$ the predicted density at its measured log range. The range model uses

$$v_{ic}=a_{ic}(p_{ic}/M)^{\kappa_i},\qquad E_{ic}=-\log v_{ic}.$$

$M$ is the common maximum density of a Student-t component at the minimum permitted scale. $\kappa_i$ is one when neighboring context is available and zero otherwise. The semantic prediction is $\arg\min_c E_{ic}$ and the unknown score is $\min_c E_{ic}$. Both evidence terms refer to the same class.

The predictive distribution is a three-component Student-t mixture on **log range**, with three degrees of freedom and a minimum scale of 0.001. Its normalized density includes the scale term: broader predictions have lower peak support. A quadratic angular offset models surface variation within a cell.

## Information available to each branch

The full-scan branch uses the point-cloud encoder, coordinates, intensity, and within-voxel offsets. The return branch first encodes each angular cell independently, then queries neighboring cells with shared class vectors and angular position. Excluding the target cell before cross-attention removes every target-cell return from its predictive context. The target measurement enters during density evaluation.

The main classification loss uses joint class support. Additional objectives train the feature branch and predictive distribution. All training labels describe normal classes; measured range provides the predictive target.

## Experimental comparisons

| Variant | Comparison |
| --- | --- |
| `joint` | Model with joint class support in semantic training |
| `semantic` | Independently trained feature-only model |
| `separate` | Same branches and joint inference; feature-only main classification loss |
| `standard` | Linear classifier with maximum-probability and energy readouts |
| `cssr` | Class-conditioned reconstruction and normal activation statistics |
| `target_available` | Range predictor can read the target cell |
| `single_component` | One Student-t component |
| `no_nll` | Predictive negative log likelihood removed |
| `no_compactness` | Feature compactness objective removed |

Fixed-weight readouts compare appearance-only support, a common density across classes, and independent evidence minima. These separate changes at inference from effects of retraining.

## Training protocol

Source training visits nuScenes twice. Adaptation visits STU sequence 206 eight times, with one source replay after every four target scans. The effective batch contains two scans. Queries are sampled across distinct allowed-label sets, with a maximum of 4,096 per scan. Training uses seeds 206, 307, and 409.

Normal development selects checkpoints by semantic mIoU; the normal objective breaks exact ties. The sampler, augmentation stream, and update budgets are paired across variants. The public default label protocol is defined in [Data preparation](docs/data.md).

## Evaluation populations

STU point metrics use labeled returns from 2.5 to 50 metres, retaining scans with at least five anomalous points. Within an eligible scan, small anomalous instances remain in the point population. Raw return order is preserved through voxelization and prediction export.

Paired detection compares recall at specified normal false-positive budgets on the same normal-point population. High-confidence unknown subsets are defined by an independently trained feature-only model. Semantic analysis counts corrected and newly introduced errors on identical normal points. Instance coverage requires at least half of an instance's eligible points to be detected.

Distribution diagnostics report interval coverage and width. Runtime excludes disk reading and global metric calculation and includes scan preparation, transfer, network execution, and reconstruction of original point outputs.
