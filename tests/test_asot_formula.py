"""Regression tests for the paper-consistent ASOT objective and gradients."""
import torch

import _path  # noqa: F401
from pa_decode.asot_bridge import asot


def test_fgw_gradient_matches_scalar_formula_on_feasible_directions():
    torch.manual_seed(7)
    dtype = torch.float64
    B, N, K = 1, 9, 4
    T = torch.rand(B, N, K, dtype=dtype) + 0.2
    T = T / T.sum(dim=2, keepdim=True) / N
    Ck = torch.rand(B, N, K, dtype=dtype)
    radius, alpha = 0.34, 0.63
    Cv = asot.construct_Cv_filter(N, radius, T.device).to(dtype)

    # A feasible tangent direction: each row sums to zero.
    X = torch.randn_like(T)
    X = X - X.mean(dim=2, keepdim=True)
    h = 1e-6

    def scalar(U):
        T_Ca = U.sum(dim=2, keepdim=True) - U
        gw = (asot.mult_Cv(Cv, T_Ca) * U).sum()
        kot = (Ck * U).sum()
        return (1.0 - alpha) * kot + alpha * gw

    fd = (scalar(T + h * X) - scalar(T - h * X)) / (2.0 * h)
    grad = asot.grad_fgw(T, Ck, alpha, Cv)
    analytic = (grad * X).sum()
    assert torch.allclose(fd, analytic, atol=2e-7, rtol=2e-6), (fd.item(), analytic.item())


def test_entropy_gradient_matches_scalar_formula():
    torch.manual_seed(11)
    dtype = torch.float64
    T = torch.rand(1, 5, 3, dtype=dtype) + 0.3
    T = T / T.sum(dim=2, keepdim=True) / 5
    X = torch.randn_like(T)
    X = X - X.mean(dim=2, keepdim=True)
    eps, h = 0.037, 1e-6

    def scalar(U):
        return eps * (U * torch.log(U)).sum()

    fd = (scalar(T + h * X) - scalar(T - h * X)) / (2.0 * h)
    grad = eps * (torch.log(T) + 1.0)
    analytic = (grad * X).sum()
    code_grad = -asot.grad_entropy(T, eps)
    assert torch.allclose(code_grad, grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(fd, analytic, atol=2e-7, rtol=2e-6)
