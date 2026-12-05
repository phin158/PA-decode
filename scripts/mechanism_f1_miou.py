"""E8 (pre-registered in docs/preregistration_extra.md): F1 and mIoU of the experiments that change one component at a
time (Table V of the paper, Table C.1 of the thesis). Same trained models, same configurations (lambda, w, source)
selected by PA-decode, same metrics as the main results (F1 = exact expectation of the authors' eval_f1).

  target change : PA-decode - (same lambda, w = 0)          from the decoding cache, no re-solving
  shuffled pihat: PA-decode - mean of the 5 permutations    re-solved exactly as mechanism.intervene
  sensitivity   : (beta = 1) - (beta = 0)                   re-solved exactly as mechanism.intervene

mechanism.intervene only keeps confusion matrices, which give MoF and mIoU but not F1 (F1 needs the frame labels of
every segment). Here the same problems are re-solved and the frame labels are kept. Checks (the script stops if one
fails): beta = 0 reproduces the cached PA-decode segmentation; the confusion matrices equal those of
mechanism.intervene when its cache exists; the MoF columns reproduce Table V.

    python scripts/mechanism_f1_miou.py --data-dir data --cache-dir cache --out-dir results
"""
import argparse
import os
import time
import zlib

import numpy as np
import pandas as pd
import torch

import _path  # noqa: F401
from pa_decode import config as cfg
from pa_decode.data import make_ds
from pa_decode.decode import BASE_IDX, CFGS
from pa_decode.experiment import add_common_args, experiment_from_args
from pa_decode.mechanism import I_DOSE0, VAR, _pstar, chosen_of
from pa_decode.metrics import conf_mat, f1_exact, hungarian, unit_eval
from pa_decode.pipeline import run_until
from pa_decode.solver import segment_asot_pa, video_cost
from pa_decode.train import load_model
from pa_decode.utils import t_ci

METRICS = ['MoF', 'F1', 'mIoU']
I_PERM = [VAR.index(f'perm{j}') for j in range(cfg.N_PERM)]
I_DOSE1 = VAR.index('dose1.0')


@torch.no_grad()
def solve_variants(exp, ds, a, s):
    """Same problems as mechanism.intervene (same permutations, same targets, same solver), frame labels kept."""
    path = exp.path('e8', f'{ds}_{a}_s{s}_p{cfg.N_PERM}.npz')
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    run, info, kw = exp.dec[(ds, a, s)], exp.uinfo[(ds, a)], exp.eval_kw(ds)
    K, C = run['conf'].shape[2], run['conf'].shape[3]
    nv, offs = len(info['names']), run['offs']
    chp = chosen_of(exp, ds, s, cfg.M_PA)[a]
    pstar = _pstar(run, info)
    rng = np.random.default_rng(zlib.crc32(f'{ds}|{a}|{s}'.encode()))
    perms = np.stack([rng.permutation(K) for _ in range(cfg.N_PERM)])
    segs = np.zeros((len(VAR), offs[-1]), dtype=np.int16)
    conf = np.zeros((len(VAR), nv, K, C), dtype=np.int64)
    m = dobj = None
    for v in range(nv):
        c = CFGS[chp[v]]
        if c['kind'] != 'pa':          # PA-decode fell back to w = 0 for this fold: every variant = that configuration
            segs[:, offs[v]:offs[v + 1]] = run['segs'][chp[v], offs[v]:offs[v + 1]]
            conf[:, v] = run['conf'][chp[v], v]
            continue
        if m is None:
            m, dobj = load_model(exp, ds, a, s), make_ds(exp, ds, a, None, False)
        ph = run[f"pihat_{c['src']}"]
        tg = [ph[p] for p in perms] + [(1 - b) * ph + b * pstar for b in cfg.BETAS]
        dys = torch.tensor(np.stack([(1 - c['w']) / K + c['w'] * t for t in tg]), dtype=torch.float32, device=exp.device)
        cost, _ = video_cost(m, dobj[v][0], exp.device)
        T = segment_asot_pa(cost.expand(len(VAR), -1, -1), dys, [c['lam']] * len(VAR), **kw)
        pred = T.argmax(2).cpu().numpy()
        segs[:, offs[v]:offs[v + 1]] = pred
        for j in range(len(VAR)):
            conf[j, v] = conf_mat(pred[j], info['gt'][v], K, C)
    ref = run['segs'][np.repeat(chp, np.diff(offs)), np.arange(offs[-1])]      # cached PA-decode labels, frame by frame
    agree = (segs[I_DOSE0] == ref).mean()
    assert agree >= 0.999, f'{ds}/{a}/s{s}: beta = 0 reproduces the cached PA-decode labels on only {agree:.4f} of the frames'
    v7 = exp.path('v7', f'{ds}_{a}_s{s}_p{cfg.N_PERM}.npz')
    if os.path.exists(v7):
        assert np.array_equal(np.load(v7)['conf'], conf), f'{ds}/{a}/s{s}: confusion matrices differ from mechanism.intervene'
    out = dict(segs=segs, conf=conf, agree=np.array(agree))
    np.savez_compressed(path, **out)
    del m
    if exp.device.type == 'cuda':
        torch.cuda.empty_cache()
    return out


def three(R, info, j):
    """MoF, F1, mIoU (%) of variant j, exactly as unit_eval of the main results (Full protocol, exact F1)."""
    M = R['conf'][j].sum(0)
    pr, gl = hungarian(M)
    tp = M[pr, gl].astype(float)
    n_act = int((M.sum(0) > 0).sum())
    mapk = np.full(M.shape[1], -1)
    mapk[gl] = pr
    chosen = np.full(len(info['names']), j)
    return np.array([100 * tp.sum() / M.sum(), f1_exact(R, info, chosen, mapk),
                     100 * (tp / (M[pr].sum(1) + M[:, gl].sum(0) - tp)).sum() / n_act])


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    exp = experiment_from_args(p.parse_args())
    run_until(exp, 'point', checks=False)
    base_of = np.array([BASE_IDX[cfg.LAMBDAS.index(c['lam'])] for c in CFGS])
    rows, t0 = [], time.time()
    for ds in exp.datasets:
        for s in exp.seeds[ds]:
            for a in exp.units_of(ds):
                run, st, info = exp.dec[(ds, a, s)], exp.stab[(ds, a, s)], exp.uinfo[(ds, a)]
                nv = len(info['names'])
                chp = chosen_of(exp, ds, s, cfg.M_PA)[a]
                ones = np.ones(nv)
                pa = unit_eval(run, st, chp, ones, info)[0]
                same_lam = unit_eval(run, st, base_of[chp], ones, info)[0]
                z = solve_variants(exp, ds, a, s)
                R = dict(offs=run['offs'], segs=z['segs'], conf=z['conf'])
                d0 = three(R, info, I_DOSE0)
                assert np.allclose(d0, pa, atol=1e-6), f'{ds}/{a}/s{s}: beta = 0 gives {d0}, PA-decode {pa}'
                perm = np.mean([three(R, info, j) for j in I_PERM], 0)
                d1 = three(R, info, I_DOSE1)
                for k, mt in enumerate(METRICS):
                    rows.append(dict(ds=ds, act=a, seed=s, metric=mt, pa=pa[k], target_change=pa[k] - same_lam[k],
                                     pa_minus_shuffled=pa[k] - perm[k], sensitivity=d1[k] - d0[k]))
        print(f'{exp.label(ds)}: done ({(time.time() - t0) / 60:.1f} min)')
    df = pd.DataFrame(rows)
    df.to_csv(exp.out('e8_mechanism_f1_miou_units.csv'), index=False)
    seed = df.groupby(['ds', 'metric', 'seed'])[['target_change', 'pa_minus_shuffled', 'sensitivity']].mean().reset_index()
    seed.to_csv(exp.out('e8_mechanism_f1_miou_seeds.csv'), index=False)
    out = []
    for (ds, mt), q in seed.groupby(['ds', 'metric']):
        r = dict(setting=exp.label(ds), metric=mt)
        for col in ['target_change', 'pa_minus_shuffled', 'sensitivity']:
            lo, hi = t_ci(q[col].values)
            r[col] = f'{q[col].mean():+.2f} [{lo:.2f}, {hi:.2f}]'
        out.append(r)
    tab = pd.DataFrame(out).set_index(['setting', 'metric']).sort_index()
    tab.to_csv(exp.out('e8_mechanism_f1_miou.csv'))
    print('\nE8. Table V with MoF / F1 / mIoU (mean over seeds, per-seed CI95). The MoF rows must equal Table V.')
    print(tab.to_string())


if __name__ == '__main__':
    main()
