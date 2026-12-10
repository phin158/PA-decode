# Pre-registration of the additional experiments (E1–E4, E6)

Written on 2026-11-28, **before any of these experiments was run**. Commit this file to the repository before running
the notebooks, so that its date is recorded by git. The criteria below must not be changed after the results are seen;
every result is reported whether the criterion is met or not.

> **Status (2026-12-10, added after all parts were run; the text below is unchanged).** The thesis reports E3 (with its
> extension), E8 and E9–E12. The code of the parts that are not reported (E1, E2, E4, E6, E7, E13) was removed from the
> `main` branch to keep the repository limited to what the thesis uses; it is kept in the git history (tag
> `experiments-archive`). E7 is also kept on the `formula-consistent` branch.

E5 (20 more seeds) was planned in a draft of this document and dropped before anything was run, because of the GPU
budget; the numbering of the other parts is kept.

Common definitions (same as the main experiment):

- Settings: Breakfast, YTI, 50 Salads Mid (FS), 50 Salads Eval (FSeval), Desktop Assembly (DA).
- **G1 settings** = the three settings on which PA-decode met criterion G1 in the main experiment: Breakfast, DA, FSeval.
- Full protocol (Hungarian matching over all videos of an activity), mean over activities.
- ASOT = authors' decoding (λ = 0.01, uniform target); ASOT-λ = λ selected by 2-fold CV; PA-decode = (λ, w, source)
  selected by 2-fold CV with labels, exactly as in the main experiment.
- Per-seed CI95 = t interval over the per-seed differences.

## E1 – Segmental metrics (Edit, F1@10/25/50) — from cache

Metrics of MS-TCN `eval.py` (same code as the supervised experiment), computed on the frames with a ground-truth label
(YTI background frames, label −1, are removed before computing segments). Predicted clusters are mapped to classes by
the Full-protocol Hungarian matching; unmatched clusters get a label that never matches.

- Report for ASOT, ASOT-λ and PA-decode, 5 settings, 10 seeds.
- **Criterion E1:** on each G1 setting, mean ΔEdit(PA-decode − ASOT-λ) ≥ −0.5 and mean ΔF1@50 ≥ −0.5.

## E2 – Solver iterations and initialization — from cache

The configurations selected for ASOT-λ and PA-decode are re-solved with: 50 and 100 mirror-descent iterations
(uniform initialization T⁰ = p qᵀ, as in the authors' code), and with initialization T⁰ = p νᵀ (25 and 100 iterations).
The 25-iteration uniform-initialization result is the cached one (checked by re-solving the first unit).

- **Criterion E2:** on each G1 setting and for every solver variant, ΔMoF(PA-decode − ASOT-λ) > 0 with per-seed CI95
  lower bound > 0, and |ΔMoF(variant) − ΔMoF(25 iterations)| < 1.0.

## E3 – Post-hoc proportion adjustment without re-solving — from cache

Baseline "Post-hoc": the ASOT plan T(λ) (uniform target) is reweighted column-wise, label_i = argmax_j T_ij · ν_j / q_j
with ν = (1 − w)q + w π̂ — i.e. the proportions are applied after decoding instead of inside the UOT problem.
Same grid (λ, w, source), same 2-fold selection with labels as PA-decode (w = 0 gives ASOT-λ).

- **Criterion E3 (re-solving matters):** ΔMoF(PA-decode − Post-hoc) > 0 with per-seed CI95 lower bound > 0 on at least
  2 of the 3 G1 settings. Post-hoc − ASOT-λ is also reported.

## E4 – Label-free parameter selection (leave-one-dataset-out) — from cache

For a target setting, one configuration (λ, w, source) is chosen by the mean MoF on the **other** settings (10 seeds),
using no label of the target setting; when the target is FS or FSeval, both 50 Salads settings are excluded (same videos).
The chosen configuration is applied to every video of the target setting.

- Reported: PA-LODO (candidates = PA-decode grid incl. w = 0), ASOT-LODO (λ only), ASOT, ASOT-λ, PA-decode.
- **Criterion E4:** ΔMoF(PA-LODO − ASOT) > 0 with per-seed CI95 lower bound > 0 on at least 2 of the 3 G1 settings.
  (ASOT, λ = 0.01, is the label-free reference.)

## E6 – PA-decode on PEOT (Li, Vu & Gall, ECCV 2026)

PEOT is trained with the authors' code and the commands of their README for probabilistic embeddings, on Breakfast,
YTI, FSeval and DA (PEOT does not report 50 Salads Mid), 10 seeds, using the **last epoch** (no checkpoint selected on
test results). The PEOT cost matrix (1 − features·clustersᵀ + temporal prior) is decoded with the same grid and the
same 2-fold selection as in the main experiment: PEOT (authors' decoding, λ = 0.01), PEOT-λ and PA-decode.

- **Criterion E6:** PA-decode − PEOT-λ meets G1 (as defined in the main experiment) on at least 2 of the 4 settings.

If PEOT cannot be trained within the Kaggle limits, the reason is reported instead of a result.

## Implementation notes (fixed before running, 2026-11-28)

- E2/E3 re-solve with a copy of the mirror-descent solver of `solver.segment_asot_pa`; the copy must reproduce the
  cached 25-iteration segmentation (agreement is written to `extra_results.json`).
- E6, PEOT code: repository derkbreeze/PEOT at commit fbc9c11. `train.py` is run with text patches that only change
  I/O (save the last-epoch checkpoint; train every activity — the script contains debugging filters that train only
  Breakfast/coffee and YTI/changing_tire; read our data folder) and run the per-epoch test evaluation only at the last
  epoch (the DataLoader iterator is still created, so the random stream is unchanged).
- E6, Desktop Assembly: `train.py` uses K = 23 clusters while `test.py` uses 22, which does not match the trained
  codebook; the trained K = 23 is used.
- E6, decoding: the GCN of `test.py` on the chain graph is computed in an equivalent tridiagonal form (checked against
  the authors' dense form); our decoding with λ = 0.01 must reproduce the evaluation printed by `train.py`.

## E7 – ASOT as written in the paper instead of the authors' code (added 2026-12-02, before running)

**Question.** The ASOT paper and the authors' code differ. (a) The paper writes the GW term as α⟨CᵛTCᵃ, T⟩, whose
gradient is 2αCᵛTCᵃ; the code uses the gradient αCᵛTCᵃ, i.e. GW weight α/2 (checked with autograd,
`solver.check_gw_gradient`). (b) The paper mentions the temporal prior ρR only for the pseudo-labels of training; the
code also adds it at test time. All results so far use the code. Our advisor asked for the ASOT pipeline implemented
as the paper describes it. Does the conclusion of Table III still hold?

**Design.** ASOT is trained again (all five settings, seeds 0–9, same hyper-parameters) with the GW weight of the paper,
in the pseudo-labels of training and in every decoding (`PA_GW_SCALE=2`). The temporal prior at test time is a run
option (`PA_TEST_RHO`, 1 = kept as in the code, 0 = removed as in a literal reading of the paper); the value used is
written in the results. PA-decode then uses the same grid, the same 2-fold selection and the same metrics (F1 as in the
authors' evaluation code). As in Table III, the best run of PA-decode in each setting is compared with the published ASOT
results (Table 1 of Xu & Gould); the mean over runs and ASOT (λ = 0.01) trained and decoded by us are reported as well.

**Criterion.** The conclusion of Table III is unchanged if the best run of PA-decode (paper version) is above the
published ASOT MoF on the four comparable settings (Breakfast, 50 Salads Mid, 50 Salads Eval, Desktop Assembly). YTI is
reported but not compared (reconstructed labels). Check: the code version must reproduce the values of Table III.

## E8 – F1 and mIoU of the experiments that change one component at a time (added 2026-12-05, before running)

**Question.** Table V of the paper (Table C.1 of the thesis) reports only MoF, whereas the ablation table of ASOT
(Table 2 of Xu & Gould) reports MoF, F1 and mIoU. Do the three columns of Table V that use the selected configuration
give the same picture with F1 and mIoU?

**Design.** Same trained models, same configurations (λ, w, source) selected by PA-decode, same metrics as the main
results (Full protocol, F1 = exact expectation of the authors' `eval_f1`, mIoU as in their `metrics.py`), mean over
activities within a seed, then mean and per-seed CI95 over the 10 seeds. YTI uses the original numeric labels.

- Target change: PA-decode − (same λ, w = 0), from the decoding cache.
- Shuffled π̂: PA-decode − mean over the 5 permutations of `mechanism.intervene` (same random permutations).
- Sensitivity: (β = 1) − (β = 0), β as in `mechanism.intervene`.

The column "shared-configuration upper bound − PA-decode" is a bound on MoF-based selection and stays MoF only.
Script: `scripts/mechanism_f1_miou.py` (re-solves the same problems as `mechanism.intervene` and keeps the frame
labels, which F1 needs).

**Checks (the script stops if one fails).** β = 0 reproduces the cached PA-decode labels (≥ 99.9% of frames) and its
MoF / F1 / mIoU equal those of the main results; the confusion matrices equal those of `mechanism.intervene` when its
cache is present; the MoF rows must equal Table V.

**Reporting.** This adds metrics to an experiment that has already been run; no new hypothesis and no decision depends
on it. The F1 and mIoU values are reported for all five settings, whatever their sign, as mean [per-seed CI95]. A
difference is described as clearly different from 0 only if its CI95 excludes 0. If F1 or mIoU disagree with MoF
(for example a negative F1 or mIoU difference where the MoF difference is positive), this is stated in the text.

## E3 (extension) and E9–E13 – analyses requested in a review of the thesis (added 2026-12-05, before running)

All parts use the trained models and the decoding cache of the main experiment (YTI: original numeric labels); nothing
is retrained and the method is not changed. p* = true dataset proportions of an activity mapped to the clusters exactly
as PA-true-proportions (uses labels, only to measure errors); TV = half the sum of absolute differences. Means are over
activities within a run, then over the 10 runs, with per-seed CI95. Every result is reported whatever its sign.

**E3 (extension).** E3 above is re-run with the same code (`run_extra_analyses.py --parts E3`) on all five settings, so
that 50 Salads Mid and YTI (original labels) are included, with MoF, F1 and mIoU. The criterion of E3 is unchanged and
still refers to the three G1 settings; PA-decode − Post-hoc on 50 Salads Mid and YTI is reported without a criterion.

**E9 – error of the proportion estimate.** TV(uniform, p*), TV(π̂_codes, p*), TV(π̂_plan, p*) and TV(ν, p*) for the
target ν actually used by PA-decode, and the number of (activity, run) units in which π̂ is closer to p* than the
uniform target. Descriptive, no criterion. If these values differ from the distances quoted in the current text
(Section 5.4.1), the text is updated to the E9 values.

**E10 – YTI per activity and the background hypothesis.** For each YTI activity: share of background frames, the E9
errors, the target change (PA-decode − same λ with w = 0) in MoF, F1 and mIoU, and the frames whose label changes
between these two decodings: background or action frames; among action frames, wrong→right and right→wrong under the
Full-protocol matching of each decoding. **Hypothesis (H-bg):** the change of target falls mostly on background frames,
i.e. the share of background frames among the changed frames exceeds the share of background frames overall.
**Criterion:** supported if the per-seed CI95 of (background share among changed frames − background share) is above 0.
If not supported, the sentence of Section 5.4.1 is kept as an unverified hypothesis and the result is reported.

**E11 – imbalance of the datasets (labels only).** Per activity, averaged per dataset: share of the largest and the
smallest class, their ratio, TV to the uniform distribution over the C ground-truth classes, normalised entropy,
background share, mean segment length and number of segments per video. Descriptive.

**E12 – decoding cost.** On the Kaggle T4 GPU, for the run of Table III and the first activity of each setting, up to
30 videos (one warm-up video not recorded): time of the cost matrix, of one ASOT solve (λ = 0.01), of the second
(PA-decode) solve, and of the 90-configuration grid used for selection, plus peak GPU memory. Descriptive.

**E13 – selection and spread of the results.** (a) Number of times each w, source and λ is picked in the 20 selection
rounds of each setting. (b) PA-decode over the 10 runs: mean ± std of MoF, F1 and mIoU, and the best run (the run of
Table III). (c) For the run of Table III: per-video MoF change between PA-decode and the authors' decoding of the same
model (as in Fig. 4), the number of videos that improve / get worse / do not change (|change| ≤ 0.05), and the videos at
the 10th, 50th and 90th percentile of the change, drawn as in Fig. 4 (selection rule fixed here, not chosen by eye).

Script: `scripts/thesis_extra.py --parts E9,E10,E11,E12,E13`.
