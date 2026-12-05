"""E9-E13 (pre-registered in docs/preregistration_extra.md, 2026-12-05): analyses requested in a review of the thesis,
computed from the cache of the main experiment (trained models + decoded grid); nothing is retrained.

  E9   error of the proportion estimate: TV(uniform, p*), TV(pihat_codes, p*), TV(pihat_plan, p*), TV(final target, p*)
  E10  YTI per activity + background check: background share, proportion errors, target change (PA-decode - same lambda,
       w = 0), and which frames change label when the target changes (background / action, wrong->right / right->wrong)
  E11  imbalance of the true action proportions per dataset (labels only, no model)
  E12  decoding cost per video on the GPU: cost matrix, one ASOT solve, PA-decode (two solves), the 90-configuration grid
  E13  (a) configurations (lambda, w, source) picked in the 20 selection rounds of each setting
       (b) PA-decode over the 10 runs: mean +- std and best run (MoF / F1 / mIoU)
       (c) failure cases: videos at the 10th, 50th and 90th percentile of the per-video MoF change, run of Table III

p* = true dataset proportions of the activity, mapped to the clusters exactly as PA-true-proportions (uses labels; used
only to measure errors). TV(x, y) = half the sum of absolute differences.

    python scripts/thesis_extra.py --data-dir data --cache-dir cache --out-dir results --parts E9,E10,E11,E12,E13
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import _path  # noqa: F401
import make_asot_style_figures as F
from pa_decode import config as cfg
from pa_decode.data import make_ds
from pa_decode.decode import BASE_IDX, CFGS, IDX_PAPER
from pa_decode.experiment import add_common_args, experiment_from_args
from pa_decode.figures import per_video_mof
from pa_decode.mechanism import TV, _pstar, chosen_of
from pa_decode.metrics import hungarian, unit_eval
from pa_decode.pipeline import run_until
from pa_decode.selection import evaluate, ones_weights, select_configs
from pa_decode.solver import segment_asot_pa, video_cost
from pa_decode.train import load_model
from pa_decode.utils import t_ci

BASE_OF = np.array([BASE_IDX[cfg.LAMBDAS.index(c['lam'])] for c in CFGS])     # w = 0 configuration with the same lambda
LOG = {}


def target_of(c, run, K):
    if c['kind'] == 'base':
        return np.full(K, 1. / K)
    return (1 - c['w']) / K + c['w'] * np.asarray(run[f"pihat_{c['src']}"], dtype=np.float64)


def mean_ci(x):
    x = np.asarray(x, float)
    lo, hi = t_ci(x)
    return float(x.mean()), float(lo), float(hi)


def fmt(m, lo, hi, d=3):
    return f'{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'


def run_seed(exp, ds):
    s = F.RUN.get(ds)
    if s not in exp.seeds[ds]:
        s = exp.seeds[ds][0]
        w = f'{ds}: run of Table III not available, seed {s} used'
        if w not in LOG.setdefault('warnings', []):
            LOG['warnings'].append(w)
    return s


# ----------------------------------------------------------------------------- E9
def run_e9(exp, out):
    rows = []
    for ds in exp.datasets:
        for s in exp.seeds[ds]:
            for a in exp.units_of(ds):
                run, info = exp.dec[(ds, a, s)], exp.uinfo[(ds, a)]
                K = run['conf'].shape[2]
                ps = _pstar(run, info)
                chp = chosen_of(exp, ds, s, cfg.M_PA)[a]
                rows.append(dict(ds=ds, act=a, seed=s, tv_uniform=TV(np.full(K, 1. / K), ps),
                                 tv_codes=TV(run['pihat_codes'], ps), tv_plan=TV(run['pihat_plan'], ps),
                                 tv_target=float(np.mean([TV(target_of(CFGS[i], run, K), ps) for i in chp])),
                                 w_mean=float(np.mean([CFGS[i]['w'] if CFGS[i]['kind'] == 'pa' else 0. for i in chp]))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'E9_units.csv'), index=False)
    sd = df.groupby(['ds', 'seed']).mean(numeric_only=True).reset_index()
    tab = []
    for ds, q in sd.groupby('ds', sort=False):
        r = {'setting': exp.label(ds)}
        for c in ['tv_uniform', 'tv_codes', 'tv_plan', 'tv_target']:
            r[c] = fmt(*mean_ci(q[c]))
        u = df[df.ds == ds]
        r['pihat_plan closer than uniform (units)'] = f"{int((u.tv_plan < u.tv_uniform).sum())}/{len(u)}"
        r['pihat_codes closer than uniform (units)'] = f"{int((u.tv_codes < u.tv_uniform).sum())}/{len(u)}"
        tab.append(r)
    tab = pd.DataFrame(tab).set_index('setting')
    tab.to_csv(os.path.join(out, 'E9_proportion_error.csv'))
    print('E9. Proportion error (TV to p*, lower = closer; mean over seeds [per-seed CI95]):\n', tab.to_string(), flush=True)


# ----------------------------------------------------------------------------- E10
def correct_frames(run, info, chosen):
    """Correct / incorrect flag of every scored frame under the Full-protocol matching of the given decoding."""
    nv, offs = len(info['names']), run['offs']
    M = run['conf'][chosen, np.arange(nv)].sum(0)
    pr, gl = hungarian(M)
    k2c = np.full(M.shape[0], -2)
    k2c[pr] = gl
    pred = np.concatenate([run['segs'][chosen[v], offs[v]:offs[v + 1]] for v in range(nv)]).astype(np.int64)
    return pred, k2c[pred]


def run_e10(exp, out):
    if 'YTI' not in exp.datasets:
        print('E10: YTI not in --datasets, skipped')
        return
    ds, rows = 'YTI', []
    for s in exp.seeds[ds]:
        for a in exp.units_of(ds):
            run, st, info = exp.dec[(ds, a, s)], exp.stab[(ds, a, s)], exp.uinfo[(ds, a)]
            nv, K = len(info['names']), run['conf'].shape[2]
            chp = chosen_of(exp, ds, s, cfg.M_PA)[a]
            same = BASE_OF[chp]
            ps = _pstar(run, info)
            g = np.concatenate(info['gt']).astype(np.int64)
            bg = g < 0
            pa_pred, pa_cls = correct_frames(run, info, chp)
            sm_pred, sm_cls = correct_frames(run, info, same)
            ch = pa_pred != sm_pred
            act = ~bg
            ok_pa, ok_sm = (pa_cls == g) & act, (sm_cls == g) & act
            m_pa, m_sm = unit_eval(run, st, chp, np.ones(nv), info)[0], unit_eval(run, st, same, np.ones(nv), info)[0]
            rows.append(dict(act=a, seed=s, n_frames=len(g), bg_share=bg.mean(),
                             tv_uniform=TV(np.full(K, 1. / K), ps), tv_plan=TV(run['pihat_plan'], ps),
                             tv_codes=TV(run['pihat_codes'], ps),
                             w_mean=float(np.mean([CFGS[i]['w'] if CFGS[i]['kind'] == 'pa' else 0. for i in chp])),
                             changed=int(ch.sum()), changed_bg=int((ch & bg).sum()), changed_action=int((ch & act).sum()),
                             bg_share_of_changed=float((ch & bg).sum() / max(ch.sum(), 1)),
                             wrong_to_right=int((~ok_sm & ok_pa & act).sum()), right_to_wrong=int((ok_sm & ~ok_pa & act).sum()),
                             wrong_to_right_changed=int((~ok_sm & ok_pa & ch).sum()),
                             right_to_wrong_changed=int((ok_sm & ~ok_pa & ch).sum()),
                             target_change_MoF=m_pa[0] - m_sm[0], target_change_F1=m_pa[1] - m_sm[1],
                             target_change_mIoU=m_pa[2] - m_sm[2]))
    df = pd.DataFrame(rows)
    df['excess_bg_among_changed'] = df.bg_share_of_changed - df.bg_share
    df.to_csv(os.path.join(out, 'E10_yti_units.csv'), index=False)
    per_act = df.groupby('act').mean(numeric_only=True).drop(columns=['seed'])
    per_act.to_csv(os.path.join(out, 'E10_yti_activities.csv'))
    seed_lvl = df[df.changed > 0].groupby('seed')['excess_bg_among_changed'].mean()
    m, lo, hi = mean_ci(seed_lvl.values) if len(seed_lvl) > 1 else (float('nan'),) * 3
    LOG['E10'] = dict(excess_bg_among_changed=[m, lo, hi], n_seeds=int(len(seed_lvl)),
                      verdict='no frame changed' if len(seed_lvl) == 0 else 'SUPPORTED' if lo > 0 else 'not supported')
    cols = ['bg_share', 'tv_uniform', 'tv_plan', 'w_mean', 'bg_share_of_changed', 'wrong_to_right', 'right_to_wrong',
            'target_change_MoF', 'target_change_F1', 'target_change_mIoU']
    print('E10. YTI per activity (mean over seeds):\n', per_act[cols].round(3).to_string(), flush=True)
    print('E10. Share of changed frames that are background minus share of background frames '
          f'(mean over seeds [CI95]): {fmt(m, lo, hi)} -> {LOG["E10"]["verdict"]}', flush=True)


# ----------------------------------------------------------------------------- E11
def run_e11(exp, out):
    rows = []
    for ds in exp.datasets:
        for a in exp.units_of(ds):
            info = exp.uinfo[(ds, a)]
            C = info['C']
            g_all = np.concatenate(info['gt']).astype(np.int64)
            g = g_all[g_all >= 0]
            p = np.bincount(g, minlength=C) / len(g)
            pp = p[p > 0]
            seg_len, seg_n = [], []
            for gv in info['gt']:
                gv = np.asarray(gv)
                gv = gv[gv >= 0]
                if len(gv) == 0:
                    continue
                b = np.concatenate([[0], np.where(gv[1:] != gv[:-1])[0] + 1, [len(gv)]])
                seg_len += list(np.diff(b))
                seg_n.append(len(b) - 1)
            rows.append(dict(ds=ds, act=a, n_videos=len(info['names']), C=C, K=info['K'], largest=p.max(), smallest=pp.min(),
                             ratio_largest_smallest=p.max() / pp.min(), tv_to_uniform=TV(p, np.full(C, 1. / C)),
                             norm_entropy=float(-(pp * np.log(pp)).sum() / np.log(C)),
                             background=float((g_all < 0).mean()), mean_segment_frames=float(np.mean(seg_len)),
                             segments_per_video=float(np.mean(seg_n))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'E11_imbalance_activities.csv'), index=False)
    tab = df.groupby('ds', sort=False).agg(activities=('act', 'count'), n_videos=('n_videos', 'sum'), largest=('largest', 'mean'),
                                           smallest=('smallest', 'mean'), ratio=('ratio_largest_smallest', 'mean'),
                                           tv_to_uniform=('tv_to_uniform', 'mean'), norm_entropy=('norm_entropy', 'mean'),
                                           background=('background', 'mean'), mean_segment_frames=('mean_segment_frames', 'mean'),
                                           segments_per_video=('segments_per_video', 'mean'))
    tab.index = [exp.label(d) for d in tab.index]
    tab.to_csv(os.path.join(out, 'E11_imbalance.csv'))
    print('E11. Imbalance of the true proportions (mean over the activities of a dataset):\n', tab.round(3).to_string(), flush=True)


# ----------------------------------------------------------------------------- E12
def _sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()


@torch.no_grad()
def run_e12(exp, out, max_videos=30):
    rows, dev = [], exp.device
    for ds in exp.datasets:
        s = run_seed(exp, ds)
        a = exp.units_of(ds)[0]
        run, info, kw = exp.dec[(ds, a, s)], exp.uinfo[(ds, a)], exp.eval_kw(ds)
        m, dobj = load_model(exp, ds, a, s), make_ds(exp, ds, a, None, False)
        K = run['conf'].shape[2]
        chp = chosen_of(exp, ds, s, cfg.M_PA)[a]
        lam_all = [c['lam'] for c in CFGS[:90]]
        assert all(c['kind'] in ('base', 'pa') for c in CFGS[:90])
        uni = torch.full((1, K), 1. / K, device=dev)
        nv = min(len(info['names']), max_videos)
        for v in range(-1, nv):                                    # v = -1: warm-up, not recorded
            vv = max(v, 0)
            c = CFGS[chp[vv]]
            if c['kind'] != 'pa':
                c = dict(kind='pa', lam=c['lam'], w=1., src='plan')   # time a re-solve even if this fold fell back to w = 0
            nu = torch.tensor(target_of(c, run, K), dtype=torch.float32, device=dev)[None]
            feat = dobj[vv][0]
            if dev.type == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            _sync(dev); t0 = time.perf_counter()
            cost, _ = video_cost(m, feat, dev)
            _sync(dev); t1 = time.perf_counter()
            segment_asot_pa(cost, uni, [cfg.LAM_PAPER], **kw)
            _sync(dev); t2 = time.perf_counter()
            mem1 = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == 'cuda' else float('nan')
            segment_asot_pa(cost, nu, [c['lam']], **kw)
            _sync(dev); t3 = time.perf_counter()
            mem2 = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == 'cuda' else float('nan')
            dys = torch.tensor(np.stack([target_of(CFGS[i], run, K) for i in range(90)]), dtype=torch.float32, device=dev)
            chunk = 40 if dev.type == 'cuda' else 16                          # same chunks as decode.py
            for s0 in range(0, 90, chunk):
                n = min(chunk, 90 - s0)
                segment_asot_pa(cost.expand(n, -1, -1), dys[s0:s0 + n], lam_all[s0:s0 + n], **kw)
            _sync(dev); t4 = time.perf_counter()
            if v >= 0:
                rows.append(dict(ds=ds, act=a, seed=s, video=v, frames=int(cost.shape[1]), cost_ms=1e3 * (t1 - t0),
                                 solve_ms=1e3 * (t2 - t1), resolve_ms=1e3 * (t3 - t2), grid90_ms=1e3 * (t4 - t3),
                                 peak_mb_asot=mem1, peak_mb_pa=mem2))
        del m
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        print(f'E12 {exp.label(ds)}: {nv} videos timed', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'E12_timing_videos.csv'), index=False)
    df['asot_ms'] = df.cost_ms + df.solve_ms
    df['pa_ms'] = df.cost_ms + df.solve_ms + df.resolve_ms
    tab = df.groupby('ds', sort=False).agg(videos=('video', 'count'), frames=('frames', 'mean'), asot_ms=('asot_ms', 'mean'),
                                           pa_ms=('pa_ms', 'mean'), grid90_ms=('grid90_ms', 'mean'),
                                           peak_mb_asot=('peak_mb_asot', 'max'), peak_mb_pa=('peak_mb_pa', 'max'))
    tab['pa_over_asot'] = tab.pa_ms / tab.asot_ms
    tab.index = [exp.label(d) for d in tab.index]
    tab.to_csv(os.path.join(out, 'E12_timing.csv'))
    LOG['E12'] = dict(device=str(dev), gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu',
                      torch=torch.__version__)
    print(f'E12. Decoding time per video ({LOG["E12"]["gpu"]}; pihat itself is a mean of column sums, computed once per '
          'activity):\n', tab.round(2).to_string(), flush=True)


# ----------------------------------------------------------------------------- E13
def run_e13(exp, out):
    # (a) configurations picked in the selection rounds
    rows = []
    for ds in exp.datasets:
        W = ones_weights(exp, ds)
        for s in exp.seeds[ds]:
            _, picks = select_configs(exp, ds, s, cfg.M_PA, 'mof', W)
            for f, i in enumerate(picks):
                c = CFGS[i]
                rows.append(dict(ds=ds, seed=s, fold=f, lam=c['lam'], w=c['w'] if c['kind'] == 'pa' else 0.,
                                 src=c['src'] if c['kind'] == 'pa' else '-'))
    pk = pd.DataFrame(rows)
    pk.to_csv(os.path.join(out, 'E13a_picks.csv'), index=False)
    freq = []
    for ds, q in pk.groupby('ds', sort=False):
        r = {'setting': exp.label(ds), 'rounds': len(q)}
        r.update({f'w={w:g}': int((q.w == w).sum()) for w in [0.] + list(cfg.WS)})
        r.update({f'src={x}': int((q.src == x).sum()) for x in cfg.SRCS})
        r['lambda (median)'] = float(q.lam.median())
        r['lambda >= 0.16'] = int((q.lam >= 0.16).sum())
        freq.append(r)
    freq = pd.DataFrame(freq).set_index('setting')
    freq.to_csv(os.path.join(out, 'E13a_pick_frequency.csv'))
    print('E13a. Configurations picked in the selection rounds:\n', freq.to_string(), flush=True)

    # (b) PA-decode over the 10 runs
    rows = []
    for ds in exp.datasets:
        W = ones_weights(exp, ds)
        for s in exp.seeds[ds]:
            a1 = evaluate(exp, ds, s, cfg.M_PA, 'mof', W, exact=True)[0]
            rows.append(dict(ds=ds, seed=s, MoF=a1[0], F1=a1[1], mIoU=a1[2]))
    ps = pd.DataFrame(rows)
    ps.to_csv(os.path.join(out, 'E13b_pa_per_run.csv'), index=False)
    tab = []
    for ds, q in ps.groupby('ds', sort=False):
        r = {'setting': exp.label(ds), 'runs': len(q)}
        for mt in ['MoF', 'F1', 'mIoU']:
            r[mt] = f'{q[mt].mean():.2f} ± {q[mt].std(ddof=1):.2f}'
        b = q.loc[q.MoF.idxmax()]
        r['best run (MoF / F1 / mIoU)'] = f'{b.MoF:.2f} / {b.F1:.2f} / {b.mIoU:.2f}'
        tab.append(r)
    tab = pd.DataFrame(tab).set_index('setting')
    tab.to_csv(os.path.join(out, 'E13b_pa_mean_std.csv'))
    print('E13b. PA-decode over the runs (mean ± std) and best run:\n', tab.to_string(), flush=True)

    # (c) failure cases: per-video MoF change, run of Table III
    rows = []
    for ds in exp.datasets:
        s = run_seed(exp, ds)
        for a in exp.units_of(ds):
            run, info = exp.dec[(ds, a, s)], exp.uinfo[(ds, a)]
            nv = len(info['names'])
            acc_as, _ = per_video_mof(exp, ds, a, s, np.full(nv, IDX_PAPER))
            acc_pa, _ = per_video_mof(exp, ds, a, s, chosen_of(exp, ds, s, cfg.M_PA)[a])
            for v in range(nv):
                rows.append(dict(ds=ds, act=a, seed=s, v=v, name=os.path.basename(str(info['names'][v])),
                                 ASOT=100 * acc_as[v], PA=100 * acc_pa[v], change=100 * (acc_pa[v] - acc_as[v])))
    pv = pd.DataFrame(rows)
    pv.to_csv(os.path.join(out, 'E13c_per_video.csv'), index=False)
    dist, picks = [], []
    for ds, q in pv.groupby('ds', sort=False):
        dist.append(dict(setting=exp.label(ds), videos=len(q), increase=int((q.change > 0.05).sum()),
                         decrease=int((q.change < -0.05).sum()), unchanged=int((q.change.abs() <= 0.05).sum()),
                         median_change=float(q.change.median())))
        for pct in (10, 50, 90):
            target = np.percentile(q.change, pct)
            r = q.iloc[(q.change - target).abs().argsort().iloc[0]]
            picks.append(dict(ds=ds, pct=pct, act=r.act, v=int(r.v), name=r['name'], ASOT=r.ASOT, PA=r.PA, change=r.change))
    pd.DataFrame(dist).set_index('setting').to_csv(os.path.join(out, 'E13c_distribution.csv'))
    picks = pd.DataFrame(picks)
    picks.to_csv(os.path.join(out, 'E13c_failure_case_videos.csv'), index=False)
    print('E13c. Videos at the 10th / 50th / 90th percentile of the per-video MoF change:\n', picks.round(2).to_string(),
          flush=True)
    F.plt.rcParams.update(F.PAPER_RC)
    for ds, q in picks.groupby('ds', sort=False):
        s = run_seed(exp, ds)
        fig = F.plt.figure(figsize=(3.4, 0.75 * len(q) + 0.3))
        outer = fig.add_gridspec(len(q), 1, hspace=0.6, left=0.2, right=0.92, top=0.95, bottom=0.04)
        for k, r in enumerate(q.itertuples()):
            rows_ = F.method_rows(exp, ds, r.act, s, r.v)
            F.draw_bars(fig, outer[k], rows_, exp.uinfo[(ds, r.act)]['C'], f'{r.name} ({r.pct}th percentile)')
        F.save(fig, out, f'E13c_failure_cases_{ds}')


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument('--parts', default='E9,E10,E11,E12,E13')
    p.add_argument('--timing-videos', type=int, default=30, help='E12: number of videos timed per setting')
    a = p.parse_args()
    exp = experiment_from_args(a)
    run_until(exp, 'point', checks=False)
    out = exp.out('thesis_extra')
    os.makedirs(out, exist_ok=True)
    parts = a.parts.split(',')
    for name, fn in [('E11', run_e11), ('E9', run_e9), ('E10', run_e10), ('E13', run_e13),
                     ('E12', lambda e, o: run_e12(e, o, a.timing_videos))]:
        if name in parts:
            print(f'=== {name} ===', flush=True)
            t0 = time.time()
            fn(exp, out)
            LOG.setdefault('time_min', {})[name] = round((time.time() - t0) / 60, 2)
            with open(os.path.join(out, 'thesis_extra.json'), 'w', encoding='utf-8') as f:
                json.dump(LOG, f, indent=1, default=str)
    print(json.dumps(LOG, indent=1, default=str))


if __name__ == '__main__':
    main()
