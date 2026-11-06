# Dataset layout

Raw datasets are deliberately excluded from Git. Keep the following filenames
and NumPy layout: `[inline, crossline, sample]`. Seismic arrays and matching
label arrays must have identical shapes; labels are integer classes `0..5`.

## Netherlands F3

Source: [facies classification benchmark](https://github.com/yalaudah/facies_classification_benchmark)
(Zenodo record `3755060`).

Place files in `data/f3_model/`:

| File | Shape |
|---|---:|
| `train_seismic.npy` | `(401, 701, 255)` |
| `train_labels.npy` | `(401, 701, 255)` |
| `test1_seismic.npy` | `(200, 701, 255)` |
| `test1_labels.npy` | `(200, 701, 255)` |
| `test2_seismic.npy` | `(601, 200, 255)` |
| `test2_labels.npy` | `(601, 200, 255)` |

## Parihaka

Put the two source files below in `data/Parihaka/`:

```text
parihaka_seismic.sgy
parihaka_labels.sgy
```

Then run `python -m data_process.split_parihaka`. The output under
`data/Parihaka/splits/` is:

| Split | Crossline range | Shape |
|---|---:|---:|
| train | `2..534` | `(590, 533, 1006)` |
| validation | `545..622` | `(590, 78, 1006)` |
| test | `633..782` | `(590, 150, 1006)` |

Crosslines `535..544` and `623..632` are excluded as spatial buffer zones.
The complete split definition, class counts and training normalization values
are versioned in `Parihaka/split_metadata.json`.

