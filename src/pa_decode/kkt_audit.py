"""Gradient and KKT audits for PA-decode / ASOT."""
import numpy as np
import torch


def entropy_primitive(T, eps, delta=1e-12):
    """Primitive whose derivative is eps*log(T+delta), the solver's safeguarded field."""
    u = T + delta
    phi = u * torch.log(u) - u
    phi0 = delta * np.log(delta) - delta
    return float(eps) * (phi - phi0).sum()


def solver_consistent_objective(T, cost, Cv_filter, eps, alpha, asot_module, delta=1e-12):
    """Scalar whose gradient equals ASOT's mirror-descent field (up to row constants)."""
    TCa = T.sum(dim=2, keepdim=True) - T
    CvTCa = asot_module.mult_Cv(Cv_filter, TCa)
    q = (CvTCa * T).sum()
    linear = (cost * T).sum()
    return (1.0 - alpha) * linear + 0.5 * alpha * q + entropy_primitive(T, eps, delta)


def solver_gradient(T, cost, Cv_filter, eps, alpha, asot_module):
    return asot_module.grad_fgw(T, cost, alpha, Cv_filter) - asot_module.grad_entropy(T, eps)


def tangent_direction(T, seed=0):
    gen = torch.Generator(device=T.device)
    gen.manual_seed(int(seed))
    z = torch.randn(T.shape, dtype=T.dtype, device=T.device, generator=gen)
    z = z - (T * z).sum(dim=2, keepdim=True) / T.sum(dim=2, keepdim=True)
    X = T * z
    return X / torch.linalg.vector_norm(X).clamp_min(1e-30)


def directional_gradient_check(T, cost, Cv_filter, eps, alpha, asot_module,
                               h=1e-5, seed=0, delta=1e-12):
    T = T.detach().clone().requires_grad_(True)
    cost = cost.detach()
    X = tangent_direction(T.detach(), seed)
    with torch.no_grad():
        fp = solver_consistent_objective(T + h * X, cost, Cv_filter, eps, alpha, asot_module, delta)
        fm = solver_consistent_objective(T - h * X, cost, Cv_filter, eps, alpha, asot_module, delta)
        fd = (fp - fm) / (2.0 * h)
    grad = solver_gradient(T, cost, Cv_filter, eps, alpha, asot_module)
    analytic = (grad * X).sum()
    abs_err = torch.abs(fd - analytic)
    rel_err = abs_err / torch.maximum(torch.maximum(torch.abs(fd), torch.abs(analytic)),
                                      torch.tensor(1e-12, dtype=T.dtype, device=T.device))
    obj = solver_consistent_objective(T, cost, Cv_filter, eps, alpha, asot_module, delta)
    ag = (torch.autograd.grad(obj, T)[0] * X).sum()
    return {
        "fd_directional": float(fd.detach().cpu()),
        "analytic_directional": float(analytic.detach().cpu()),
        "fd_abs_error": float(abs_err.detach().cpu()),
        "fd_rel_error": float(rel_err.detach().cpu()),
        "autograd_directional": float(ag.detach().cpu()),
        "autograd_vs_solver_abs_error": float(torch.abs(ag-analytic).detach().cpu()),
        "direction_row_sum_max": float(X.sum(dim=2).abs().max().detach().cpu()),
        "min_perturbed_plan": float((T.detach()-h*X).min().cpu()),
    }


def additive_kkt_fit(grad_G):
    A = -np.asarray(grad_G, dtype=np.float64)
    if A.ndim != 2 or not np.isfinite(A).all():
        raise ValueError("grad_G must be a finite matrix")
    a = A.mean(axis=1)
    beta = A.mean(axis=0) - A.mean()
    R = A - a[:, None] - beta[None, :]
    return {"beta": beta, "row_potential": a,
            "inner_kkt_rmse": float(np.sqrt(np.mean(R * R))),
            "inner_kkt_max_abs": float(np.max(np.abs(R)))}


def kkt_residuals(grad_G, marginal, nu, lam):
    grad_G = np.asarray(grad_G, dtype=np.float64)
    m, nu = np.asarray(marginal, dtype=np.float64), np.asarray(nu, dtype=np.float64)
    if grad_G.ndim != 2 or grad_G.shape[1] != m.size or m.shape != nu.shape:
        raise ValueError("Incompatible gradient/marginal shapes")
    if np.any(m <= 0) or np.any(nu <= 0) or lam <= 0:
        raise ValueError("m, nu, lambda must be strictly positive")
    fit = additive_kkt_fit(grad_G)
    outer_grad = grad_G + float(lam) * (np.log(m / nu + 1e-12) + 1.0)[None, :]
    outer_res = outer_grad - outer_grad.mean(axis=1, keepdims=True)
    beta_res = fit["beta"] - float(lam) * (np.log(m / nu + 1e-12) + 1.0)
    beta_res -= beta_res.mean()
    return {"beta": fit["beta"], "inner_kkt_rmse": fit["inner_kkt_rmse"],
            "inner_kkt_max_abs": fit["inner_kkt_max_abs"],
            "outer_kkt_inf": float(np.max(np.abs(outer_res))),
            "outer_kkt_rms": float(np.sqrt(np.mean(outer_res ** 2))),
            "beta_outer_stationarity_inf": float(np.max(np.abs(beta_res)))}
