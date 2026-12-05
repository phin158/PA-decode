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
├── run_unsupervised.sh          # full unsupervised pipeline (all steps below)
├── run_supervised.sh            # MS-TCN++ + ASOT / PA-decode post-processing
├── requirements.txt
├── scripts/                     # command-line entry points (one per pipeline step)
│   ├── prepare_data.py          #   0. build data/<dataset>/{features,groundTruth,mapping}
│   ├── train_asot.py            #   1. train ASOT with the authors' code
│   ├── decode.py                #   2. decode with the full grid (PA-decode, variants, oracles)
│   ├── evaluate.py              #   3. 2-fold selection, metrics, bootstrap, per-seed tables, verdicts
│   ├── analyze_mechanism.py     #   4. why PA-decode helps (decomposition, permutation, dose-response)
│   ├── make_figures.py          #   5. qualitative bars, transport plans, sensitivity to λ
│   ├── check_cache.py           #   Phase 1: are the v6 models / decoding files found?
│   ├── compare_v6.py            #   Phase 1: results.json == v6 results (criterion R1)
│   ├── evaluate_pervideo.py     #   Phase 1: Per-Video protocol
│   ├── dump_video_stats.py      #   Phase 1: per-video statistics + re-solve check (criterion R3)
│   └── run_supervised.py        #   supervised experiment (Table 3 of ASOT + PA-decode)
├── src/pa_decode/
│   ├── config.py                # all hyper-parameters, grid, pre-registered criteria
│   ├── asot_bridge.py           # imports the authors' ASOT code (third_party/action_seg_ot)
│   ├── data.py                  # dataset preparation (YTI: original numeric labels), folds, evaluation units
│   ├── train.py                 # ASOT training wrapper (same call order as the authors' train.py)
│   ├── solver.py                # PA-decode solver, PA-integral, PA-minmax (+ self-checks vs. ASOT)
│   ├── decode.py                # decoding grid and cached decoding
│   ├── metrics.py               # MoF / exact-expectation F1 / mIoU (identical to the authors' metrics.py)
│   ├── selection.py             # 2-fold selection, point estimates, bootstrap
│   ├── report.py                # result tables, significance tests, verdicts, results.json
│   ├── wvideo.py                # upper bound of choosing w per video
│   ├── mechanism.py             # mechanism analysis
│   ├── figures.py               # figures of the paper
│   ├── pipeline.py              # runs the cached stages in order
│   ├── pervideo.py              # Per-Video protocol (Hungarian per video)
│   ├── videostats.py            # per-video proportion estimates, entropy, true proportions (diagnostics)
│   └── supervised/              # MS-TCN++ model, training, eval.py metrics, post-processing, tables
├── tests/                       # unit tests + toy data generator for smoke tests
└── docs/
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
python scripts/analyze_mechanism.py  # -> results/mechanism_*.csv, results/figures/dose.pdf
python scripts/make_figures.py       # -> results/figures/{qual_bars,matrices,sensitivity_lambda}.pdf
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

## Phase 1: reproduction from the v6 caches and Per-Video protocol

`run_phase1.sh` re-uses the trained models and decoding files of the Kaggle v6 run (nothing is trained again), checks
that this repository gives exactly the v6 numbers, adds the Per-Video protocol (second block of Table 1 of ASOT) and saves
per-video statistics for the next method. The criteria were fixed before running; see [docs/PHASE1.md](docs/PHASE1.md).
The Per-Video protocol is not reported in the paper.

```bash
V6_JSON=/path/to/pa_asot_v6_results.json bash run_phase1.sh
```

| Result | Output |
|---|---|
| Per-Video comparison with published methods | `results/pervideo_main.csv` |
| Check against the authors' `trainer.test` | `results/pervideo_check_trainer.csv` |

## Supervised experiment (MS-TCN++ on 50 Salads)

This experiment follows Section 7.4 / Table 3 of ASOT. MS-TCN++ is trained with 3 refinement stages (MS) and
without them (SS), on 5 splits × 3 seeds. ASOT and PA-decode are then applied as post-processing. Here `π̂` comes
from the labels of the **training** split. The metrics are Acc, Edit and F1@{10, 25, 50}, as in MS-TCN `eval.py`.
This experiment is not reported in the paper.

```bash
bash run_supervised.sh --data-dir /path/to/data/50salads   # MS-TCN format; downloaded from Zenodo if omitted
```

## Additional experiments (reviewer requests)

Pre-registered in [`docs/preregistration_extra.md`](docs/preregistration_extra.md) before they were run. These
experiments are not reported in the paper.

| Part | What | Script |
|---|---|---|
| E1 | segmental metrics Edit, F1@{10,25,50} (MS-TCN `eval.py`) of ASOT and PA-decode | `run_extra_analyses.py` |
| E2 | selected configurations re-solved with 50 / 100 iterations and with the start T0 = p νᵀ | `run_extra_analyses.py` |
| E3 | post-hoc baseline: ASOT plan reweighted by ν/q after decoding, same grid and selection | `run_extra_analyses.py` |
| E4 | label-free selection: one configuration chosen by leave-one-dataset-out | `run_extra_analyses.py` |
| E8 | F1 and mIoU of the one-component-at-a-time experiments (Table V: target change, shuffled π̂, sensitivity β) | `scripts/mechanism_f1_miou.py` |
| E9–E13 | proportion error, YTI per activity and background check, dataset imbalance, decoding cost, picked configurations, failure cases | `scripts/thesis_extra.py` |
| E6 | PA-decode on the PEOT backbone (Li, Vu & Gall, ECCV 2026), authors' code and README commands | `--backbone peot`, `run_peot.py` |

```bash
bash run_extra.sh E1,E2,E3,E4   # -> results/extra/
bash run_extra.sh E6            # -> results_peot/ (clones derkbreeze/PEOT at commit fbc9c11 into third_party/PEOT)
```

For E6, PEOT is trained with the authors' `train.py`; the only changes (applied as text patches in
`src/pa_decode/peot.py`) save the last-epoch checkpoint, train every activity (the script had debugging filters
that train only one activity), read our data folder, and skip the per-epoch test evaluation except at the last epoch
(the random stream is unchanged). `run_peot.py` checks that our decoding of each PEOT model with the authors' test
setting reproduces the authors' own evaluation printed by `train.py`.

## Tests and smoke test

```bash
python -m pytest -q                                   # solver and metric checks (no data)
python tests/make_toy_data.py --out toy_data          # tiny synthetic datasets
for s in train_asot decode evaluate analyze_mechanism make_figures; do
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

This code builds on [ASOT](https://github.com/mingu6/action_seg_ot) (MIT License) and
[MS-TCN2](https://github.com/sj-li/MS-TCN2). The datasets were released by their respective authors.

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
