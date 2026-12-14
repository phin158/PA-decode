# Applying Optimal Transport to Unsupervised Action Segmentation

Code for **PA-decode** (proportion-adaptive decoding), a test-time change to
[ASOT](https://github.com/mingu6/action_seg_ot) (Xu & Gould, *Temporally Consistent Unbalanced Optimal Transport for
Unsupervised Action Segmentation*, CVPR 2024).

ASOT decodes each video by solving a fused Gromov-Wasserstein unbalanced optimal transport problem. In this problem,
a KL term pulls the action marginal of the transport plan towards the **uniform** distribution `q = 1/K`. Real
activities are imbalanced (a few actions take most of the frames). PA-decode keeps the trained ASOT model and the
solver unchanged and only replaces the target of the KL term:

```
ν_w = (1 − w) · 1/K + w · π̂
```

- `π̂` estimates the action proportions of the activity **without labels**. It comes from the same model, either
  from the codes (mean soft assignment, `codes`) or from the ASOT transport plan (mean column mass, `plan`).
- `(λ, w, source)` is selected by **2-fold cross-validation** over videos. One configuration is shared by all
  activities of a dataset.
- With `w = 0`, PA-decode is exactly ASOT. PA-decode is compared with the results published in the ASOT paper.

<p align="center"><img src="docs/overview.png" width="85%"></p>

## Results

Comparison with the published ASOT results under the Full protocol (Table III of our paper). The values are
MoF / F1 / mIoU (%). The numbers of the other unsupervised methods are given in Table III of the paper, taken from
Table 1 of ASOT.

| Method | Breakfast | YTI | 50 Salads Mid | 50 Salads Eval | Desktop Assembly |
|---|---|---|---|---|---|
| ASOT (published) | 56.1 / 38.3 / 18.6 | 52.9 / 35.1 / 24.7 | 46.2 / 37.4 / 24.9 | 59.3 / 53.6 / 30.1 | 70.4 / 68.0 / 45.9 |
| **PA-decode (ours)** | 58.54 / 38.51 / 17.67 | 49.55 / 34.29 / 21.36 | 47.61 / 41.48 / 26.55 | 63.08 / 56.40 / 31.41 | 72.34 / 75.63 / 51.97 |
| ΔMoF | +2.44 | −3.35 | +1.41 | +3.78 | +1.94 |

PA-decode reaches a higher MoF than the published ASOT results on four of the five settings, but not on YTI, where
it is lower on all three metrics. The role of `w` and the source of the gain are analysed in the appendix of the paper
(Tables IV and V).

## Repository structure

```
pa-decode/
├── setup.sh                     # clone ASOT (pinned commit) + pip install
├── run_unsupervised.sh          # main pipeline (data, training, decoding, evaluation, mechanism, figures)
├── run_extra.sh                 # additional analyses of the thesis (E3, E8, E9–E12)
├── requirements.txt
├── scripts/                     # command-line entry points (one per pipeline step)
│   ├── prepare_data.py          #   0. build data/<dataset>/{features,groundTruth,mapping}
│   ├── train_asot.py            #   1. train ASOT with the authors' code
│   ├── decode.py                #   2. decode with the full grid (PA-decode, variants, oracles)
│   ├── evaluate.py              #   3. 2-fold selection, metrics, bootstrap, per-seed tables
│   ├── analyze_mechanism.py     #   4. mechanism analysis (one component changed at a time)
│   ├── make_asot_style_figures.py # 5. figures of the paper and the thesis
│   ├── run_extra_analyses.py    #   E3: post-hoc baseline
│   ├── mechanism_f1_miou.py     #   E8: F1 / mIoU of the mechanism table
│   ├── thesis_extra.py          #   E9–E12: proportion error, YTI background, imbalance, decoding cost
│   └── check_cache.py           #   are the cached models / decoding files found?
├── src/pa_decode/
│   ├── config.py                # all hyper-parameters, grid, pre-registered criteria
│   ├── asot_bridge.py           # imports the authors' ASOT code (third_party/action_seg_ot)
│   ├── data.py                  # dataset preparation (YTI: original numeric labels), folds, evaluation units
│   ├── train.py                 # ASOT training wrapper (same call order as the authors' train.py)
│   ├── solver.py                # PA-decode solver, PA-integral, PA-minmax (+ self-checks vs. ASOT)
│   ├── decode.py                # decoding grid and cached decoding
│   ├── metrics.py               # MoF / exact-expectation F1 / mIoU (identical to the authors' metrics.py)
│   ├── selection.py             # 2-fold selection, point estimates, bootstrap
│   ├── report.py                # result tables, significance tests, results.json
│   ├── wvideo.py                # upper bound of choosing w per video
│   ├── mechanism.py             # mechanism analysis
│   ├── figures.py               # helpers shared by the figure scripts
│   ├── pipeline.py              # runs the cached stages in order
│   └── utils.py
├── tests/                       # unit tests + toy data generator for smoke tests
└── docs/                        # pre-registration of the additional analyses, notebook mapping
```

## Installation

```bash
git clone <this repository> pa-decode && cd pa-decode
bash setup.sh            # clones mingu6/action_seg_ot @ 0c4c86b1 into third_party/ and installs requirements
python -m pytest -q      # quick unit tests (no data needed)
```

The experiments were run on Kaggle (T4 GPU). The code was also tested locally with Python 3.13, PyTorch 2.x and
PyTorch Lightning 2.x. A GPU is recommended; everything also runs on CPU, but more slowly.

## Data

The datasets follow the layout of the ASOT repository:

```
data/<FS | desktop_assembly | Breakfast | YTI>/
    features/      groundTruth/      mapping/mapping.txt   (+ mappingeval.txt for 50 Salads)
```

`scripts/prepare_data.py` builds this layout. It searches the folders given with `--raw-root` and downloads any
missing dataset from the links in the ASOT README: Breakfast, YTI and 50 Salads from the
[HOWTO of unsup_temp_embed](https://github.com/Annusha/unsup_temp_embed/blob/master/HOWTO_master.md), and Desktop
Assembly from Google Drive.

```bash
python scripts/prepare_data.py --raw-root /path/to/already/downloaded/data   # optional --raw-root
```

**YTI labels.** The public YTI release has, for every video `X`, a ground-truth file `X` with one **numeric code**
per feature frame (background = `-1`; each activity has its own range of codes) and a file `X_idt` with action names at
a different frame rate. `mapping/` contains three tables. `mapping.txt` maps every code to itself; this is the table
read by the ASOT loader, so the classes are the original codes. `data.prepare_yti_ground_truth` copies the numeric
files and `mapping.txt` unchanged and checks that the label length equals the number of feature frames and that every
activity has exactly `K` classes after removing the background (changing_tire 11, coffee 10, cpr 7, jump_car 12,
repot 8). Background frames (63.4% of all frames) are excluded at evaluation, as with `-x -1` in the authors' scripts.
The `_idt` files, `gtidx2labels.txt` and `mapping_idxlabel.txt` are not used. An earlier version of this code
converted the codes to names with `gtidx2labels.txt`; that table merges some steps (changing_tire 11 → 10 classes,
cpr 7 → 5), which made the YTI task easier than in ASOT. All YTI results reported in the paper use the original labels.

## Running the experiments

Run everything with `bash run_unsupervised.sh`, or run the steps one at a time. Every step caches its outputs in
`cache/`, so re-running a step only loads what is already done.

```bash
python scripts/train_asot.py         # 180 ASOT models (5 settings × activities × 10 seeds)
python scripts/decode.py             # 150 decoding configurations per (activity, seed)
python scripts/evaluate.py           # -> results/*.csv, results/results.json
python scripts/analyze_mechanism.py  # -> results/mechanism_*.csv
python scripts/make_asot_style_figures.py   # -> results/figures_asot_style/fig*.pdf
```

Common options:

| Option | Effect |
|---|---|
| `--datasets FSeval,Breakfast` | run a subset (`FSeval`, `FS`, `desktop_assembly`, `Breakfast`, `YTI`) |
| `--seeds 0,1,2` | run fewer seeds (default: 0–9) |
| `--quick` | smoke test: 2 epochs, 3 seeds, 30 bootstrap rounds (numbers are not meaningful) |
| `--device cpu` | force CPU |

In our runs, training one ASOT model took about 1.2 min (50 Salads), 1.8 min (Desktop Assembly), 1.7 min (Breakfast)
and 0.25 min (YTI) on a Kaggle T4 GPU.

### Where each part of the paper comes from

| Paper | Output |
|---|---|
| Table III (comparison with published methods) | `results/main_<dataset>.csv`, `results/per_seed.csv` |
| Table IV (role of `w`: PA-true-proportions, PA-integral, PA-minmax, per-video `w`) | `results/delta_<dataset>.csv`, `results/per_video_w_bound.csv` |
| Table V (experiments that change one component at a time) | `results/mechanism_results.json`, `results/mechanism_*.csv` |
| Fig. 2, 4, 5, 6, 7, 8 | `results/figures_asot_style/fig*.pdf` (`scripts/make_asot_style_figures.py`) |

### Methods compared

| Name | Description |
|---|---|
| ASOT | authors' decoding, `λ = 0.01`, uniform target |
| PA-decode | target `ν_w`; `(λ, w, source)` selected by 2-fold CV (`w = 0` is included, so it can fall back to ASOT) |
| PA-integral | variant without `w`: closed-form target `exp ∫₀¹ log ν_w dw` |
| PA-minmax | variant without `w`: smooth maximum of `KL(m‖1/K)` and `KL(m‖π̂)` |
| PA-true-proportions | `π̂` replaced by the true dataset proportions (**uses labels**, diagnostic only) |
| Oracle-video | true per-video proportions (**uses labels**, diagnostic only) |

## Additional analyses (reported in the thesis)

Pre-registered in [`docs/preregistration_extra.md`](docs/preregistration_extra.md) before they were run. They only read
the cache of the main experiment; nothing is trained again.

| Part | What | Thesis | Script |
|---|---|---|---|
| E3 | post-hoc baseline: ASOT plan reweighted by ν/q after decoding, same grid and selection, 5 settings | Section 5.5.4, Table 5.4 | `scripts/run_extra_analyses.py` |
| E8 | F1 and mIoU of the experiments that change one component at a time (target change, shuffled π̂, sensitivity β) | Table 5.3 | `scripts/mechanism_f1_miou.py` |
| E9 | error of the proportion estimate (TV distance to the true proportions) | Table 5.5 | `scripts/thesis_extra.py` |
| E10 | YTI per activity and background check (which frames change label) | Section 5.6.1 | `scripts/thesis_extra.py` |
| E11 | imbalance of the true action proportions per dataset | Table 4.1 | `scripts/thesis_extra.py` |
| E12 | decoding cost per video on a T4 GPU | Section 3.2.3 | `scripts/thesis_extra.py` |

```bash
bash run_extra.sh               # all of them -> results/extra/, results/thesis_extra/, results/e8_mechanism_f1_miou*.csv
bash run_extra.sh E3,E9         # a subset
```

Other experiments were run during the project but are not reported in the thesis (Per-Video protocol, supervised
MS-TCN++ experiment, PEOT backbone, E1, E2, E4, E7, E13). Their code was removed from this branch and is kept in the
git history (tag `experiments-archive`).

## Dual Potential Analysis (first-order mechanism)

After the normal model/decode caches are available, run:

```bash
python scripts/analyze_dual_potential.py --datasets FSeval,FS,desktop_assembly,Breakfast,YTI
```

This re-solves each video at the cross-validated PA configuration, estimates the column KKT potential from the
solver's gradient field, and reports additive-fit and exponential-tilt stationarity diagnostics. See
[`docs/DUAL_POTENTIAL_ANALYSIS.md`](docs/DUAL_POTENTIAL_ANALYSIS.md) for the derivation, outputs, and limitations.
It is a diagnostic of finite-iteration solver plans, not an exact dual certificate.

## Tests and smoke test

```bash
python -m pytest -q                                   # solver and metric checks (no data)
python tests/make_toy_data.py --out toy_data          # tiny synthetic datasets
for s in train_asot decode evaluate analyze_mechanism; do
  python scripts/$s.py --data-dir toy_data --cache-dir toy_cache --out-dir toy_results --quick
done
```

The pipeline also checks itself while it runs:

- The PA-decode solver with a uniform target reproduces `asot.segment_asot`.
- MoF and mIoU equal the authors' `metrics.py` and `trainer.test`.
- The exact-expectation F1 agrees with the authors' Monte-Carlo F1.
- Re-solving with the cached `π̂` reproduces the cached segmentation.

## Reproducibility notes

- The ASOT code is pinned at commit `0c4c86b1`.
- `KMeans` uses `n_init = 10` for the cluster initialisation.
- `np.random.random_integers` (removed in NumPy 2) is mapped to the equivalent `randint` call.
- GPU training is not bit-exact across hardware, so individual seeds may differ slightly. Decoding, selection and
  bootstrap are deterministic given the trained models.
- The decision criteria (G1, K1, K2, H, D and H1–H9) were fixed before the experiments were run. They are encoded in
  `config.py`, `report.py` and `mechanism.py`.

## Acknowledgements

This code builds on [ASOT](https://github.com/mingu6/action_seg_ot) (MIT License). The datasets were released by their respective authors.

## Citation

If you use this code, please cite ASOT:

```bibtex
@inproceedings{xu2024temporally,
  title     = {Temporally Consistent Unbalanced Optimal Transport for Unsupervised Action Segmentation},
  author    = {Xu, Ming and Gould, Stephen},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2024}
}
```

The citation of our paper will be added after publication.
