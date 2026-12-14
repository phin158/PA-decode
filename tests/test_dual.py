import numpy as np

import _path  # noqa: F401
from pa_decode.dual import additive_dual_from_gradient, dual_potential_metrics, softmax_log_target


def test_additive_dual_recovers_exact_row_column_potentials():
    rng = np.random.default_rng(3)
    a = rng.normal(size=7)
    beta = rng.normal(size=4)
    beta -= beta.mean()
    grad = -(a[:, None] + beta[None, :])
    out = additive_dual_from_gradient(grad)
    assert np.max(np.abs(out["beta"] - beta)) < 1e-10
    assert out["fit_rmse"] < 1e-10


def test_exponential_tilt_reconstruction():
    nu = np.array([0.1, 0.2, 0.3, 0.4])
    beta = np.array([-0.2, 0.1, 0.3, -0.2])
    lam = 0.7
    m = softmax_log_target(nu, beta, lam)
    out = dual_potential_metrics(nu, m, beta, lam)
    assert out["tilt_reconstruction_error_l1"] < 1e-12
    assert out["stationarity_residual_inf"] < 1e-12
    assert out["dual_tilt_l1_bound"] >= np.abs(m - nu).sum() - 1e-12


def test_dual_bound_is_zero_for_constant_potential():
    nu = np.array([0.2, 0.3, 0.5])
    beta = np.ones(3) * 4.2
    out = dual_potential_metrics(nu, nu, beta, 0.1)
    assert out["dual_oscillation"] < 1e-12
    assert out["dual_tilt_l1_bound"] < 1e-12
