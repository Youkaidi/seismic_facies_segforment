# MC-Net training and evaluation protocol

This is a reconstruction from the manuscript equations for new revision experiments. It does not establish how the original tables were generated. Use `experiments.train_mcnet_revision` for all four variants. The historical training scripts have different objectives.

| Variant | Cross-entropy | VTPM | AVAF |
|---|---|---|---|
| `baseline` | yes | | |
| `vtpm` | yes | yes | |
| `avaf` | yes | | yes |
| `full` | yes | yes | yes |

Install `requirements.txt` in a Python 3.10+ environment with an appropriate PyTorch build for your hardware. Run from the repository root. Replace the data paths as needed.

```powershell
python -m experiments.train_mcnet_revision --dataset f3 --data-root data/f3_model --output-dir revision_runs/f3_2026 --seed 2026
python -m experiments.train_mcnet_revision --dataset parihaka --data-root data/Parihaka/splits --output-dir revision_runs/parihaka_2026 --seed 2026
```

Use a fresh output directory for each run. To smoke-test, add `--smoke --epochs 1 --base-channels 4 --train-height 32 --train-width 32`. Smoke-test outputs are for verification only. `--variants full` trains just the joint model.

Inputs are paired `<split>_seismic.npy` and `<split>_labels.npy` arrays with layout `[inline, crossline, sample]` and integer labels 0–5. F3 uses `train`, `test1`, and `test2`. The last 10% of training-region inlines form the validation block and 10 inlines are excluded before the block by default. Test Set 1 uses inlines and Test Set 2 uses crosslines. Parihaka uses `train`, `validation`, and `test` plus `split_metadata.json` with training normalization statistics. Use the original, unreplaced splits provided by the data preparation workflow. The runner checks reported crossline bounds and shapes. These checks do not establish the provenance of array contents.

The VTPM uses successive samples in the shallow-to-deep direction. Prediction and label matrices are estimated over the same batch and row-normalized with additive smoothing. All entries, including self-transitions, enter the squared Frobenius loss. AVAF uses radii 1, 2 and 3. At radius `r`, offsets satisfy `dy = r` and `abs(dx) < r`; pairs outside the grid are discarded. For each class, equality of binary labels selects the KL aggregation term, and inequality selects the hinge term. The ordered Bernoulli divergence is `KL(Ber(p_deeper) || Ber(p_shallower))`. Pair losses are averaged by class, relation, and scale. Empty groups contribute zero. Each class and relation has its own softmax over scales. Each minibatch takes one network descent step with fixed scale weights, followed by one scale ascent step using the detached per-scale penalties from that forward pass. CE is shared across all four settings. These conventions and the default hyperparameters are choices for the reconstruction and should be reported for new runs.

The validation checkpoint maximizes mean IoU on the native label grid. Test logits are resized to the native grid before argmax. Each run records the split indices, seed and configuration. Each variant saves epoch losses, validation mIoU, best model weights, the learned AVAF parameters where applicable, native integer predictions, and PA, MCA, FWIoU, SAS and TVS. Prediction filenames use zero-based offsets into the split volume. `index_origin` in `configuration.json` maps those offsets to section IDs. The segmentation scores use pooled pixel counts. SAS averages normalized optimal string alignment scores across traces after collapsing consecutive identical labels. TVS counts unique directed class changes per trace. The allowed set contains off-diagonal transitions observed at least `--tvs-min-count` times in the native training labels (default 1, before smoothing). The counts and allowed set are recorded in the run configuration. TVS is undefined when there are no predicted transitions. F3 overall metrics pool both test sets before computing the scores.
