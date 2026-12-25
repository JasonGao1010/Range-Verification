# Data preparation

## Downloads

Download nuScenes v1.0-trainval, its lidarseg labels, and the STU normal training and validation sequences from their providers:

- [nuScenes](https://www.nuscenes.org/nuscenes)
- [STU dataset and format](https://github.com/kumuji/stu_dataset#-data)
- [Official LitePT-S nuScenes checkpoint](https://huggingface.co/prs-eth/LitePT/blob/main/nuscenes-semseg-litept-small-v1m1/model/model_best.pth)

The expected layout is:

```text
data/
  nuscenes/
    v1.0-trainval/     # scene, pose, calibration, lidarseg and instance metadata
    samples/LIDAR_TOP/
    lidarseg/v1.0-trainval/
  stu/
    train/
      206/            # normal adaptation: 449 scans
      201/            # normal development: 682 scans
    val/
      <sequence>/
```

The nuScenes loader needs the full trainval metadata archive, including `ego_pose.json`, `instance.json`, `attribute.json` and `sample_annotation.json`, plus the lidarseg release. Keep the indexed 32-class taxonomy in `lidarseg/category.json` or `v1.0-trainval/category.json`. Both training and validation LiDAR files are required for source preparation.

Each STU sequence uses `velodyne/*.bin`, `labels/*.label`, `poses.txt`, and `calib.txt`. CLI options `--nuscenes-root`, `--data-root`, and `--stu-root` accept alternate locations.

Download the pinned backbone:

```bash
mkdir -p assets
curl -L --fail -o assets/nuscenes.pth https://huggingface.co/prs-eth/LitePT/resolve/a8e76e92efbb2061639f5c683968bc5d248ee002/nuscenes-semseg-litept-small-v1m1/model/model_best.pth
```

The loader checks its SHA-256:

```text
95f151f6edcfbf315cd06df6afd261f2a2fde300d3c693dd26b1305d642ecc30
```

## Official-label protocol

The source reader preserves complete original scans. Its normal semantic supervision covers 19 target classes. A coarse nuScenes category supplies an allowed set of compatible target classes; the loss sums their probabilities. Official cycle attributes and uniquely matching instance cuboids refine rider-related labels. Remaining unresolved points retain coarse label sets or receive no supervised target, while staying available as input context.

Training and development follow separate official nuScenes recording scenes and logs. The source split contains 28,130 training scans and 6,019 development scans. STU sequence 206 supplies normal adaptation; sequence 201 supplies normal checkpoint selection. Original scan and label bytes are recorded in the run identity.

The default public commands use official dataset annotations. External point-level refinements are optional and change the supervision protocol. When supplied, their exact point indices, source identities, and file digests are recorded with the run. Experimental comparisons should use matching annotation inputs. This repository distributes the readers and label-mapping code; supplemental annotation files are separate inputs.

## Generate manifests

```bash
python -m src.datasets.data nuscenes --nuscenes-root data/nuscenes --output results/data/background
python -m src.datasets.data val --data-root data/stu --output assets/val.json
```

By default the validation reader requires matching scan and label filenames. If the labels cover more frames than the scan archive, use `--allow-extra-labels` on `val`. This keeps every scan in its original order, looks up labels by frame ID and fails on any missing pair. Check the resulting scan count against the intended population. See the [validation census](../results.md#validation-population).

Use a new output directory for source manifests. To include exact building refinements, pass `--normal-annotations path/to/annotations.json` during source preparation. Additional class refinements can be supplied at `assets/normal.json`; each record identifies the scan token, sample token, scene, split, original class, target semantic class, and original point slots. Retain the original annotation provenance with these external inputs.

For a labeled validation release, `assets/val.json` supports point metrics and paired comparisons. A separate `test` operation indexes test scans for prediction export when those scans are available.

## Storage

Checkpoints and point-level predictions are written beneath the selected output path. Runtime checks reserve 10 GB on that filesystem. When using a dynamically expanding virtual disk, also check free space on the host volume that stores it.
