# MC-Net for seismic facies segmentation

Minimal, reproducible PyTorch code for MC-Net on the Netherlands F3 and
Parihaka seismic facies datasets. MC-Net combines a 2-D U-Net with an
exponential logarithmic loss (ELL) and a differentiable vertical transition
probability matrix (VTPM) constraint.

The repository intentionally contains only source code, split metadata and
tests. Raw seismic volumes, labels, checkpoints and experiment outputs are not
redistributed because the arrays are several gigabytes and some exceed
GitHub's per-file limit. Obtain the datasets from their original providers and
place them as described in [`data/README.md`](data/README.md).

## Contents

```text
ablation/
  model.py             # compact 2-D U-Net
  losses.py            # ELL and differentiable VTPM loss
  run_ablation.py      # F3 training/evaluation and component ablations
data/
  README.md            # download links, layouts and expected shapes
  Parihaka/
    split_metadata.json
data_process/
  split_parihaka.py    # spatial train/validation/test split from SEG-Y
evaluation/
  segmentation_metrics.py
  geological_metrics.py
  evaluate_geological_metrics.py
experiments/
  train_parihaka_mcnet.py
```

## Installation

Python 3.9 or newer is recommended. Install a PyTorch build matching your CUDA
runtime first, then install the remaining requirements:

```bash
pip install -r requirements.txt
```

## Data preparation

### Netherlands F3

Download the benchmark arrays from the
[official facies classification benchmark](https://github.com/yalaudah/facies_classification_benchmark)
(the repository links to Zenodo record `3755060`). Put the six `.npy` files in
`data/f3_model/` using the names and shapes listed in
[`data/README.md`](data/README.md).

### Parihaka

Place `parihaka_seismic.sgy` and `parihaka_labels.sgy` in `data/Parihaka/`,
then create spatially independent splits with buffer zones:

```bash
python -m data_process.split_parihaka
```

The split geometry and training-set normalization statistics are recorded in
[`data/Parihaka/split_metadata.json`](data/Parihaka/split_metadata.json).

## Training

Run the F3 component study (CE, ELL, CE+VTPM and full MC-Net):

```bash
python -m ablation.run_ablation \
  --data-root data/f3_model \
  --variants baseline ell vtpm full \
  --epochs 60
```

Train and evaluate MC-Net on Parihaka:

```bash
python -m experiments.train_parihaka_mcnet \
  --data-root data/Parihaka/splits \
  --output-dir outputs/parihaka_mcnet \
  --epochs 60 --preload-data
```

Re-evaluate an existing best checkpoint:

```bash
python -m experiments.train_parihaka_mcnet \
  --data-root data/Parihaka/splits \
  --output-dir outputs/parihaka_mcnet \
  --evaluate-only
```

## Metrics

The code reports pixel accuracy, mean class accuracy, mean IoU and
frequency-weighted IoU. Geological consistency is measured with the reverse
vertical transition rate and the Frobenius/MSE distance between predicted and
target VTPMs. Parihaka evaluation is reported at both model-input resolution
and the restored native grid.

Evaluate saved `.npy` section predictions independently:

```bash
python -m evaluation.evaluate_geological_metrics \
  --prediction-dir path/to/predictions \
  --label-volume path/to/test_labels.npy \
  --output-dir outputs/metrics
```

## Tests

```bash
python -m unittest discover -v
```

## Data and citation notice

This repository does not relicense or redistribute the F3 or Parihaka data.
Follow the terms and citation instructions provided by the original dataset
hosts. The F3 benchmark is described by Alaudah et al., *A Machine Learning
Benchmark for Facies Classification*; the raw Parihaka-3D survey is distributed
through the SEG/New Zealand open-data ecosystem.

