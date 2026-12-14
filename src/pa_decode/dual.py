"""Dual-potential diagnostics for PA-decode.

The fitted column potential is a least-squares KKT diagnostic for the inner fixed-marginal
problem. It is NOT an exact dual certificate unless the inner stationarity conditions hold.
"""
import numpy as np


def additive_dual_from_gradient(grad_G, positive_mask=None):
    """Fit -grad_G[i,j] ~= row_potential[i] + beta[j], with gauge mean(beta)=0.

    For a strictly positive plan, this is the least-squares projection onto row+column
    potentials. If positive_mask is supplied, only those entries are used.
    """
    A = np.asarray(grad_G, dtype=np.float64)
    if A.ndim != 2 or not np.isfinite(A).all():
        raise ValueError("grad_G must be a finite 2D array")
    B = -A
    n, k = B.shape
    mask = np.ones_like(B, dtype=bool) if positive_mask is None else np.asarray(positive_mask, dtype=bool)
    if mask.shape != B.shape or np.any(mask.sum(0) == 0) or np.any(mask.sum(1) == 0):
        raise ValueError("positive_mask must cover every row and column")
    # With all entries observed, the additive least-squares projection has a closed form.
    if mask.all():
        a = B.mean(axis=1)
        beta = B.mean(axis=0) - B.mean()
        iterations = 1
    else:
        # Sparse-mask fallback: alternating conditional means with gauge mean(beta)=0.
        a = np.zeros(n)
        beta = np.zeros(k)
        for it in range(1000):
            old = np.r_[a, beta]
            for i in range(n):
                ix = mask[i]
                a[i] = np.mean(B[i, ix] - beta[ix])
            for j in range(k):
                ix = mask[:, j]
                beta[j] = np.mean(B[ix, j] - a[ix])
            beta -= beta.mean()
            if np.max(np.abs(np.r_[a, beta] - old)) < 1e-11:
                break
        iterations = it + 1
    resid = (B - a[:, None] - beta[None, :])[mask]
    return {
        "row_potential": a,
        "beta": beta,
        "fit_rmse": float(np.sqrt(np.mean(resid ** 2))),
        "fit_max_abs": float(np.max(np.abs(resid))),
        "n_fit": int(mask.sum()),
        "iterations": iterations,
    }


def softmax_log_target(nu, beta, lam):
    nu = np.asarray(nu, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    if nu.ndim != 1 or beta.shape != nu.shape or np.any(nu <= 0) or lam <= 0:
        raise ValueError("nu and beta must be same-length vectors, nu>0 and lam>0")
    x = np.log(nu) + beta / float(lam)
    x -= np.max(x)
    p = np.exp(x)
    return p / p.sum()


def dual_potential_metrics(nu, marginal, beta, lam):
    nu = np.asarray(nu, dtype=np.float64)
    m = np.asarray(marginal, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    if not (nu.shape == m.shape == beta.shape) or np.any(nu <= 0) or np.any(m <= 0):
        raise ValueError("nu, marginal, beta must have same shape and strictly positive entries")
    if lam <= 0:
        raise ValueError("lam must be positive")
    m_tilt = softmax_log_target(nu, beta, lam)
    centered = beta - lam * (np.log(m / nu) + 1.0)
    centered -= centered.mean()
    osc = float(beta.max() - beta.min())
    bound = float(2.0 * np.tanh(osc / (4.0 * lam)))
    return {
        "dual_oscillation": osc,
        "stationarity_residual_inf": float(np.max(np.abs(centered))),
        "tilt_reconstruction_error_l1": float(np.abs(m_tilt - m).sum()),
        "dual_tilt_l1_bound": bound,
        "tilt_marginal": m_tilt,
    }
