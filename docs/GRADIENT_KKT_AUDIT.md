# Gradient and KKT audit for PA-decode

This audit is designed to distinguish (i) an incorrect gradient implementation, (ii) a mismatch between the solver update field and the scalar objective used for logging, and (iii) a returned plan that has not converged to a first-order stationary point.

## Solver vector field

The PA solver updates with

```python
grad_G = asot.grad_fgw(T, cost, alpha, Cv) - asot.grad_entropy(T, eps)
grad_total = grad_G + asot.grad_kld(T, dy, lam, axis=1)
```

In the pinned ASOT implementation, `grad_entropy(T, eps) = -eps*log(T+1e-12)`. Thus the entropy contribution to the update field is `eps*log(T+1e-12)`. The audit builds a scalar primitive whose derivative is exactly this safeguarded field. The FGW primitive is

\[
(1-\alpha)\langle C^k,T\rangle + \frac{\alpha}{2}\langle C^v T C^a,T\rangle,
\quad C^a=\mathbf1\mathbf1^\top-I.
\]

The finite-difference check is performed only along directions `X` satisfying `X 1=0`, because the solver projects onto the fixed row marginal after each update. It compares the directional derivative from central finite differences, autograd of the constructed scalar primitive, and the solver's analytic gradient.

## KKT residuals

For strictly positive plans, the nested inner problem requires

\[
\nabla G(T)+a\mathbf1^\top+\mathbf1\beta^\top=0.
\]

`inner_kkt_rmse` and `inner_kkt_max_abs` measure the least-squares additive row/column fit.

For the full PA problem with only the row marginal constrained, the direct first-order condition is

\[
\nabla G(T)+\lambda\left(\log(m/\nu+10^{-12})+\mathbf1\right)+a\mathbf1^\top=0.
\]

The script therefore reports `outer_kkt_inf` and `outer_kkt_rms`, obtained by subtracting the row-wise mean from the full gradient. This direct residual is the primary first-order stationarity diagnostic. `beta_outer_stationarity_inf` independently compares the fitted column potential to the KL marginal gradient.

## Important distinction: logged objective vs solver field

The ASOT source currently available on the repository's `main` branch evaluates `fgw_obj = <grad_fgw(T), T>` and then uses `0.5 * fgw_obj` in `asot_objective`. Because `grad_fgw` contains both a linear feature term and a quadratic GW term, this halves the feature linear coefficient in the logged scalar objective. The mirror-descent update, however, uses `grad_fgw` directly. Consequently, the logged `asot_objective` scalar should not be used as the finite-difference reference for the update field. This audit constructs the scalar primitive matching the update field instead.

The public `main` source was inspected for this structural check; the local project pins ASOT commit `0c4c86b1`. Verify the same lines against that exact local commit when running the audit. Do not silently assume `main` and the pinned commit are byte-identical.

## Run

```bash
python scripts/audit_gradient_kkt.py \
  --datasets Breakfast,YTI,FS,FSeval,desktop_assembly \
  --seeds 0 \
  --max-videos 5 \
  --fd-directions 2
```

Start with a small subset. The output files are `gradient_kkt_audit.csv` and `gradient_kkt_audit_summary.csv` in the experiment output directory. Increase `--max-videos` to zero (default) only after the smoke test passes.

The audit does not change model weights, the original decoder, or the standard evaluation outputs. It re-solves the selected PA configuration and records diagnostics only.
