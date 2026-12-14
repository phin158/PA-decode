# Dual Potential Analysis (DPA)

## Purpose

This diagnostic tests the first-order mechanism predicted by the nested marginal problem

\[
g(m)=\min\{G(T):T\mathbf 1=p,\ T^\top\mathbf 1=m,\ T\geq0\},
\qquad
\min_{m\in\Delta_K}g(m)+\lambda KL(m\Vert\nu).
\]

With the Lagrangian convention

\[
\mathcal L=G(T)+a^\top(T\mathbf1-p)+
\beta^\top(T^\top\mathbf1-m)-\langle Z,T\rangle,
\]

the inner column potential satisfies \(\nabla g(m)=-\beta\), when the value function is differentiable and the inner KKT system is regular. At an interior outer optimum,

\[
\beta_j=\lambda\left(\log\frac{m_j}{\nu_j}+1\right)+c,
\qquad
m=\operatorname{softmax}(\log\nu+\beta/\lambda).
\]

The additive constant is a gauge and is removed by centering beta.

## What the implementation does

`scripts/analyze_dual_potential.py`:

1. Loads the original ASOT models and the repository's cached decode results.
2. Repeats the official two-fold PA configuration selection (`M_PA`, MoF).
3. Re-solves each video at the selected held-out configuration.
4. Requests the *internal* transport plan from `segment_asot_pa`. This plan has row sums `1/N`; the public solver return is multiplied by `N` and has row sums one.
5. Computes the exact gradient field used by the solver:
   `grad_G = asot.grad_fgw(T, cost, alpha, Cv) - asot.grad_entropy(T, eps)`.
6. Fits `-grad_G[i,j] ~= a[i] + beta[j]` by least squares, with `mean(beta)=0`.
7. Reports fit error, outer stationarity residual, exponential-tilt reconstruction error and the dual oscillation bound.

Run:

```bash
python scripts/analyze_dual_potential.py \
  --datasets FSeval,FS,desktop_assembly,Breakfast,YTI \
  --seeds 0,1,2,3,4,5,6,7,8,9
```

The script expects the usual data, trained-model cache, and decoding cache. It does not train models if the caches are present; `run_until(..., "point")` follows the repository's normal cache-aware pipeline. For a quick smoke test, use `--quick --max-videos 2`.

Outputs:
- `results/dual_potential.csv`: one row per video, including vector columns `_nu`, `_marginal`, `_beta`, `_tilt` encoded as JSON.
- `results/dual_potential_summary.csv`: dataset/source summaries.

## Interpretation and limitations

- The fitted beta is a **numerical KKT diagnostic**, not an exact dual certificate. ASOT uses a finite number of multiplicative updates (normally 25); the returned plan need not be an exact stationary point.
- A small `dual_fit_rmse` means the computed gradient is close to the row-plus-column additive subspace. A small `stationarity_residual_inf` means the fitted column potential is consistent with the outer KL stationarity equation.
- A small `tilt_reconstruction_error_l1` is expected when the stationarity residual is small; it is not independent evidence because both are computed from the same fitted beta and marginal.
- `dual_tilt_l1_bound` is the theoretical bound \(2\tanh(\operatorname{osc}(\beta)/(4\lambda))\). It should dominate the observed \(\|m-\nu\|_1\) when the exponential-tilt relation holds. It may be loose.
- The derivation of a true gradient \(\nabla g=-\beta\) requires regularity and local uniqueness/stability of the inner minimizer. The nonconvex GW term means these assumptions are not automatic.
- The analysis follows the repository's cross-validated configuration selection. Selection uses the project's existing validation protocol; the prevalence source itself remains label-free.
- The script re-solves the selected configuration and does not change the original model, training, or standard decode outputs.
