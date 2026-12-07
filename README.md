# MC-Net for seismic facies segmentation

The MC-Net implementation for the Netherlands F3 and Parihaka datasets uses a
2D U-Net with pixel-wise cross-entropy, a vertical transition probability
matrix (VTPM) loss, and an adaptive vertical affinity field (AVAF) loss. Use
[`experiments.train_mcnet_revision`](experiments/train_mcnet_revision.py) for
MC-Net and its ablations.

## Installation and data

Use Python 3.10 or newer to install the dependencies listed in
[`requirements.txt`](requirements.txt), with a PyTorch build appropriate for
your device.

```bash
pip install -r requirements.txt
```

Follow the download, preprocessing, and array layout instructions in
[`data/README.md`](data/README.md). Parihaka split metadata records the spatial
splits, buffer zones, and training-set normalization statistics. Obtain the
raw data from the original providers under their respective terms.

## Train and evaluate

```bash
python -m experiments.train_mcnet_revision --dataset f3 --data-root data/f3_model --output-dir outputs/f3_2026 --seed 2026
python -m experiments.train_mcnet_revision --dataset parihaka --data-root data/Parihaka/splits --output-dir outputs/parihaka_2026 --seed 2026
```

| Variant | Pixel-wise cross-entropy | VTPM | AVAF |
| --- | --- | --- | --- |
| `baseline` | Yes | | |
| `vtpm` | Yes | Yes | |
| `avaf` | Yes | | Yes |
| `full` | Yes | Yes | Yes |

The commands run all four variants by default. Add `--variants full` to train
the complete MC-Net only. Use a fresh output directory for each run. The
runner records the seed, split indices, and objective for each variant and
exports checkpoints, predictions, and test metrics (PA, MCA, FWIoU, SAS, and
TVS). See the [training and evaluation protocol](experiments/MCNET_REVISION.md)
for preprocessing and evaluation details.

The scripts [`ablation.run_ablation`](ablation/run_ablation.py) and
[`experiments.train_parihaka_mcnet`](experiments/train_parihaka_mcnet.py)
are retained for historical ELL experiments. The older F3 script's `full`
setting maps to ELL + VTPM with the affinity module disabled.

## Boundary and layer continuity experiment

The ELL runners also provide an opt-in `boundary_continuity` variant. It
adds two separately normalized pixel-pair losses to ELL. At labeled vertical
boundaries, it sums the negative log-probabilities of the true upper and lower
classes. Within labeled layers, it penalizes squared differences between
neighboring class probabilities, averaging the vertical and horizontal terms.
Empty groups contribute zero. The starting weights are `--lambda-boundary 0.05`
and `--lambda-continuity 0.15`. Set the latter to zero to evaluate boundary
supervision alone.

```bash
python -m ablation.run_ablation --variants full boundary_continuity --output-dir outputs/f3_boundary
python -m experiments.train_parihaka_mcnet --variant boundary_continuity --output-dir outputs/parihaka_boundary
```

Use the same variant and output directory when running Parihaka with
`--evaluate-only`.

## Tests

```bash
python -m unittest discover -v
```

## Data and citation notice

This repository does not relicense or redistribute the F3 or Parihaka data.
Follow the terms and citation instructions provided by the original dataset
hosts. The F3 benchmark is described by Alaudah et al., *A Machine Learning
Benchmark for Facies Classification*. The raw Parihaka-3D survey is distributed
through the SEG/New Zealand open-data ecosystem.
