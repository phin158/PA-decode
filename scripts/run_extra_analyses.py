"""Additional analysis E3 (pre-registered in docs/preregistration_extra.md, extended on 2026-12-05), computed from the
cache of the main experiment (trained models + decoded grid) without retraining.

  E3  post-hoc baseline: ASOT plan reweighted by nu/q after decoding (no re-solving), same grid and 2-fold selection
      (Section 5.5.4 and Table 5.4 of the thesis)

    python scripts/run_extra_analyses.py --data-dir data --cache-dir cache --out-dir results --parts E3
"""
import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy import stats

import _path  # noqa: F401
from pa_decode import config as cfg
from pa_decode.data import make_ds
from pa_decode.decode import CFGS, cfg_str
from pa_decode.experiment import add_common_args, experiment_from_args
from pa_decode.metrics import conf_mat, seg_table
from pa_decode.pipeline import run_until
from pa_decode.selection import evaluate, ones_weights
from pa_decode.solver import asot, video_cost
from pa_decode.train import load_model

G1_SETTINGS = ['Breakfast', 'desktop_assembly', 'FSeval']
LOG = {}


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float(x.mean()), float('nan'), float('nan')
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def delta_table(df, a, b, metrics, key=('ds',)):
    """Per-seed differences a - b: mean, per-seed CI95, number of seeds > 0 / < 0."""
    rows = []
    for k, q in df.groupby(list(key)):
        pa, pb = q[q.method == a].set_index('seed'), q[q.method == b].set_index('seed')
        seeds = pa.index.intersection(pb.index)
        r = dict(zip(key, k if isinstance(k, tuple) else (k,)))
        r['pair'] = f'{a} - {b}'
        r['n_seeds'] = len(seeds)
        for m in metrics:
            d = pa.loc[seeds, m] - pb.loc[seeds, m]
            mu, lo, hi = ci(d)
            r.update({f'd{m}': mu, f'd{m}_lo': lo, f'd{m}_hi': hi, f'd{m}_pos': int((d > 1e-9).sum()),
                      f'd{m}_neg': int((d < -1e-9).sum())})
        rows.append(r)
    return pd.DataFrame(rows)


def target_of(c, run, K):
    if c['kind'] == 'base':
        return np.full(K, 1. / K)
    return (1 - c['w']) / K + c['w'] * np.asarray(run[f"pihat_{c['src']}"], dtype=np.float64)


def solve(cost, dy, lam, kw, n_iter, init):
    """Mirror descent of the ASOT solver (same as solver.segment_asot_pa), batched over lambdas.
    cost: [B,N,K]; dy: [B,K]; lam: [B]."""
    B, N, K = cost.shape
    dev, dt = cost.device, cost.dtype
    dx = torch.ones((B, N, 1), device=dev, dtype=dt) / N
    dyt = dy.reshape(B, K, 1).to(dev, dt)
    lamt = torch.as_tensor(lam, device=dev, dtype=dt).reshape(-1, 1, 1)
    T = dx * (dyt.transpose(1, 2) if init == 'target' else torch.full((B, 1, K), 1. / K, device=dev, dtype=dt))
    Cv = asot.construct_Cv_filter(N, kw['radius'], dev)
    step = None
    for it in range(n_iter):
        g = asot.grad_fgw(T, cost, kw['alpha'], Cv) - asot.grad_entropy(T, kw['eps'])
        g = g + asot.grad_kld(T, dyt.transpose(1, 2), lamt, 1)
        if it == 0:
            step = 4. / g.amax(dim=(1, 2), keepdim=True)
        T = T * torch.exp(-step * g)
        T /= T.sum(dim=2, keepdim=True)
        T = torch.nan_to_num(T, posinf=0., neginf=0.)
        T = T * dx
    return T * N


# ----------------------------------------------------------------------------- E3
@torch.no_grad()
def posthoc_run(exp, ds, a, s):
    """Pseudo decoding run with the grid indices of CFGS: base = cached ASOT; pa = argmax_j T_lambda * nu_j / q_j."""
    run, info, kw = exp.dec[(ds, a, s)], exp.uinfo[(ds, a)], exp.eval_kw(ds)
    K, C, offs, nv = run['conf'].shape[2], info['C'], run['offs'], len(info['names'])
    segs = run['segs'].copy()
    conf = run['conf'].copy()
    mdl, dobj = load_model(exp, ds, a, s), make_ds(exp, ds, a, None, False)
    base = [i for i in range(len(CFGS)) if CFGS[i]['kind'] == 'base']
    lam_b = [CFGS[i]['lam'] for i in base]
    pa = [i for i in range(len(CFGS)) if CFGS[i]['kind'] == 'pa']
    for v in range(nv):
        cost, _ = video_cost(mdl, dobj[v][0], exp.device)
        dy = torch.full((len(base), K), 1. / K, dtype=cost.dtype, device=cost.device)
        T = solve(cost.expand(len(base), -1, -1), dy, lam_b, kw, kw['n_iters'][0], 'uniform')   # [L,N,K]
        g = info['gt'][v]
        for i in pa:
            c = CFGS[i]
            li = lam_b.index(c['lam'])
            nu = torch.tensor(target_of(c, run, K) * K, dtype=T.dtype, device=T.device)         # nu_j / q_j
            p = (T[li] * nu[None]).argmax(1).cpu().numpy()
            segs[i, offs[v]:offs[v + 1]] = p
            conf[i, v] = conf_mat(p, g, K, C)
    del mdl
    return dict(segs=segs, conf=conf, offs=offs)


def run_e3(exp, out):
    rows = []
    for ds in exp.datasets:
        W = ones_weights(exp, ds)
        for s in exp.seeds[ds]:
            view = SimpleNamespace(units_of=exp.units_of, uinfo=exp.uinfo, dec={}, stab={})
            for a in exp.units_of(ds):
                pr = posthoc_run(exp, ds, a, s)
                view.dec[(ds, a, s)] = pr
                view.stab[(ds, a, s)] = seg_table(exp.uinfo[(ds, a)], pr)
            a1, _, _, _, picks = evaluate(view, ds, s, cfg.M_PA, 'mof', W, exact=True)
            rows.append(dict(ds=ds, seed=s, method='Post-hoc', MoF=a1[0], F1=a1[1], mIoU=a1[2],
                             picks='; '.join(cfg_str(i) for i in picks)))
            for m in [cfg.M_ASOTL, cfg.M_PA]:
                a1, _, _, _, picks = evaluate(exp, ds, s, m, 'mof', W, exact=True)
                rows.append(dict(ds=ds, seed=s, method=m, MoF=a1[0], F1=a1[1], mIoU=a1[2],
                                 picks='; '.join(cfg_str(i) for i in picks)))
            print(f'  E3 {ds} seed {s}: done', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'E3_posthoc_per_seed.csv'), index=False)
    d = pd.concat([delta_table(df, cfg.M_PA, 'Post-hoc', ['MoF', 'F1', 'mIoU']),
                   delta_table(df, 'Post-hoc', cfg.M_ASOTL, ['MoF', 'F1', 'mIoU'])])
    d.to_csv(os.path.join(out, 'E3_posthoc_delta.csv'), index=False)
    v = {}
    for ds in G1_SETTINGS:
        r = d[(d.ds == ds) & (d.pair == f'{cfg.M_PA} - Post-hoc')]
        if len(r):
            v[ds] = bool(r.iloc[0]['dMoF'] > 0 and r.iloc[0]['dMoF_lo'] > 0)
    LOG['E3'] = dict(verdict_per_setting=v, met=sum(v.values()) >= 2)
    print('  E3 verdict:', LOG['E3'], flush=True)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument('--parts', default='E3')
    a = p.parse_args()
    exp = experiment_from_args(a)
    run_until(exp, 'point', checks=False)
    out = exp.out('extra')
    os.makedirs(out, exist_ok=True)
    parts = a.parts.split(',')
    jf = os.path.join(out, 'extra_results.json')
    if os.path.exists(jf):                       # keep the verdicts of parts run in an earlier session
        with open(jf, encoding='utf-8') as f:
            LOG.update(json.load(f))
    t0 = time.time()
    for name, fn in [('E3', run_e3)]:
        if name in parts:
            print(f'=== {name} ===', flush=True)
            fn(exp, out)
            LOG.setdefault('time_min', {})[name] = round((time.time() - t0) / 60, 1)
            with open(jf, 'w', encoding='utf-8') as f:
                json.dump(LOG, f, indent=1, default=str)
    print(json.dumps(LOG, indent=1, default=str))


if __name__ == '__main__':
    main()
