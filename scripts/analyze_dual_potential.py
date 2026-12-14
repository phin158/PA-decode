"""Dual Potential Analysis for selected PA-decode configurations.

Loads the original trained ASOT models and cached decoding/selection artifacts, re-solves
each video at its cross-validated PA configuration, and estimates the inner fixed-marginal
column potential by projecting -grad G(T) onto row+column additive potentials.

Run after the standard pipeline has produced models and caches:
    python scripts/analyze_dual_potential.py --datasets FSeval,FS --seeds 0,1
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

import _path  # noqa: F401
from pa_decode import config as cfg
from pa_decode.data import make_ds
from pa_decode.decode import CFGS
from pa_decode.dual import additive_dual_from_gradient, dual_potential_metrics
from pa_decode.experiment import add_common_args, experiment_from_args
from pa_decode.pipeline import run_until
from pa_decode.selection import evaluate, ones_weights
from pa_decode.solver import video_cost, segment_asot_pa
from pa_decode.train import load_model
from pa_decode.asot_bridge import asot


@torch.no_grad()
def analyze_video(exp, ds, act, seed, vi, config_idx, model, dataset):
    c = dict(CFGS[int(config_idx)])
    K = model.n_clusters
    cost, _ = video_cost(model, dataset[vi][0], exp.device)
    info = exp.uinfo[(ds, act)]
    if c["kind"] == "base":
        c["src"], c["w"] = "plan", 0.0
    pihat = exp.dec[(ds, act, seed)][f"pihat_{c['src']}"]
    nu = (1.0 - c["w"]) / K + c["w"] * pihat
    nu = np.maximum(nu, cfg.PIHAT_FLOOR)
    nu = nu / nu.sum()
    dy = torch.as_tensor(nu, dtype=cost.dtype, device=cost.device)[None, :]
    T_row, T_internal = segment_asot_pa(
        cost, dy, c["lam"], **exp.eval_kw(ds), return_internal=True
    )
    # T_internal has row sums 1/N, matching the theoretical transport polytope.
    N = T_internal.shape[1]
    marginal = T_internal[0].sum(0).detach().double().cpu().numpy()
    eps, alpha, radius = exp.eval_kw(ds)["eps"], exp.eval_kw(ds)["alpha"], exp.eval_kw(ds)["radius"]
    Cv = asot.construct_Cv_filter(N, radius, exp.device)
    grad_G = asot.grad_fgw(T_internal, cost, alpha, Cv) - asot.grad_entropy(T_internal, eps)
    T_np = T_internal[0].detach().double().cpu().numpy()
    positive_mask = T_np > 0.0
    fitted = additive_dual_from_gradient(
        grad_G[0].detach().double().cpu().numpy(), positive_mask=positive_mask
    )
    beta = fitted["beta"]
    met = dual_potential_metrics(nu, marginal, beta, c["lam"])
    row = dict(
        ds=ds, act=act, seed=seed, video=info["names"][vi], video_index=vi,
        config_idx=int(config_idx), lam=float(c["lam"]), w=float(c["w"]), source=c["src"],
        N=N, K=K, marginal_l1=float(np.abs(marginal - nu).sum()),
        dual_oscillation=met["dual_oscillation"],
        stationarity_residual_inf=met["stationarity_residual_inf"],
        tilt_reconstruction_error_l1=met["tilt_reconstruction_error_l1"],
        dual_tilt_l1_bound=met["dual_tilt_l1_bound"],
        dual_fit_rmse=fitted["fit_rmse"], dual_fit_max_abs=fitted["fit_max_abs"],
        dual_fit_iterations=fitted["iterations"],
        min_plan_entry=float(T_internal.min().item()),
        positive_fraction=float(positive_mask.mean()),
        row_sum_error=float((T_internal.sum(2) - 1.0 / N).abs().max().item()),
        marginal_sum=float(marginal.sum()),
    )
    # Save vectors separately for follow-up plots and per-action inspection.
    row["_nu"] = nu.tolist()
    row["_marginal"] = marginal.tolist()
    row["_beta"] = beta.tolist()
    row["_tilt"] = met["tilt_marginal"].tolist()
    return row


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--max-videos", type=int, default=0,
                        help="optional cap per activity/seed (0 = all videos)")
    parser.add_argument("--out", default=None, help="CSV output path (default: <out-dir>/dual_potential.csv)")
    args = parser.parse_args()
    exp = experiment_from_args(args)
    run_until(exp, "point", checks=False)
    rows = []
    for ds in exp.datasets:
        for seed in exp.seeds[ds]:
            W = ones_weights(exp, ds)
            # The official two-fold selection chooses one PA configuration per fold,
            # then applies it to the held-out videos. The diagnostic follows that protocol.
            _, _, _, chosen, _ = evaluate(exp, ds, seed, cfg.M_PA, "mof", W, exact=False)
            for act in exp.units_of(ds):
                info = exp.uinfo[(ds, act)]
                mdl = load_model(exp, ds, act, seed)
                dataset = make_ds(exp, ds, act, None, False)
                n = len(info["names"])
                limit = min(n, args.max_videos) if args.max_videos > 0 else n
                for vi in range(limit):
                    idx = int(chosen[act][vi])
                    rows.append(analyze_video(exp, ds, act, seed, vi, idx, mdl, dataset))
                del mdl
            print(f"{exp.label(ds)} seed {seed}: dual analysis complete", flush=True)
    if not rows:
        raise RuntimeError("No videos analyzed")
    out = args.out or exp.out("dual_potential.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    # Store vector-valued columns as JSON strings so CSV remains portable.
    for r in rows:
        for k in ("_nu", "_marginal", "_beta", "_tilt"):
            r[k] = __import__("json").dumps(r[k])
    pd.DataFrame(rows).to_csv(out, index=False)
    summary = pd.DataFrame(rows).groupby(["ds", "source"], dropna=False).agg(
        n=("video", "count"),
        marginal_l1_median=("marginal_l1", "median"),
        dual_oscillation_median=("dual_oscillation", "median"),
        stationarity_residual_median=("stationarity_residual_inf", "median"),
        tilt_error_median=("tilt_reconstruction_error_l1", "median"),
        dual_bound_median=("dual_tilt_l1_bound", "median"),
        dual_fit_rmse_median=("dual_fit_rmse", "median"),
    ).reset_index()
    summary.to_csv(os.path.splitext(out)[0] + "_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
