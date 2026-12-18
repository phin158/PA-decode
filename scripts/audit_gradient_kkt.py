"""Audit solver gradient and first-order KKT residuals on selected PA configurations.

Example:
  python scripts/audit_gradient_kkt.py --datasets Breakfast,YTI --seeds 0 --max-videos 3
"""
import argparse, os
import numpy as np
import pandas as pd
import torch
import _path  # noqa
from pa_decode import config as cfg
from pa_decode.data import make_ds
from pa_decode.decode import CFGS
from pa_decode.experiment import add_common_args, experiment_from_args
from pa_decode.pipeline import run_until
from pa_decode.selection import evaluate, ones_weights
from pa_decode.solver import video_cost, segment_asot_pa
from pa_decode.train import load_model
from pa_decode.asot_bridge import asot
from pa_decode.kkt_audit import directional_gradient_check, solver_gradient, kkt_residuals


def audit_one(exp, ds, act, seed, vi, config_idx, model, dataset, fd_directions=2):
    c = dict(CFGS[int(config_idx)])
    K = model.n_clusters
    cost, _ = video_cost(model, dataset[vi][0], exp.device)
    info = exp.uinfo[(ds, act)]
    if c['kind'] == 'base':
        c['src'], c['w'] = 'plan', 0.0
    pihat = exp.dec[(ds, act, seed)][f"pihat_{c['src']}"]
    nu = (1.0-c['w'])/K + c['w']*pihat
    nu = np.maximum(nu, cfg.PIHAT_FLOOR); nu = nu/nu.sum()
    dy = torch.as_tensor(nu, dtype=cost.dtype, device=cost.device)[None]
    kw = exp.eval_kw(ds)
    T_public, T_internal = segment_asot_pa(cost, dy, c['lam'], **kw, return_internal=True)
    T = T_internal.detach().double()
    cost = cost.detach().double()
    N = T.shape[1]
    marginal = T[0].sum(0).cpu().numpy()
    Cv = asot.construct_Cv_filter(N, kw['radius'], exp.device).to(dtype=torch.float64)
    grad = solver_gradient(T, cost, Cv, kw['eps'], kw['alpha'], asot)
    grad_np = grad[0].double().cpu().numpy()
    kkt = kkt_residuals(grad_np, marginal, nu, c['lam'])
    fds = []
    for d in range(fd_directions):
        fds.append(directional_gradient_check(T, cost, Cv, kw['eps'], kw['alpha'], asot,
                                              h=1e-5, seed=seed*1009 + vi*17 + d))
    row = {
        'ds': ds, 'act': act, 'seed': seed, 'video': info['names'][vi], 'video_index': vi,
        'config_idx': int(config_idx), 'lam': float(c['lam']), 'w': float(c['w']), 'source': c['src'],
        'N': N, 'K': K, 'row_sum_error': float((T.sum(2)-1/N).abs().max().cpu()),
        'marginal_sum_error': float(abs(marginal.sum()-1)),
        'min_plan_entry': float(T.min().cpu()),
        'positive_fraction': float((T>0).float().mean().cpu()),
        **{k:v for k,v in kkt.items() if k != 'beta'},
        'fd_abs_error_max': max(x['fd_abs_error'] for x in fds),
        'fd_rel_error_max': max(x['fd_rel_error'] for x in fds),
        'autograd_solver_error_max': max(x['autograd_vs_solver_abs_error'] for x in fds),
        'fd_direction_row_sum_max': max(x['direction_row_sum_max'] for x in fds),
        'fd_directions': fd_directions,
        '_beta': kkt['beta'].tolist(), '_nu': nu.tolist(), '_marginal': marginal.tolist(),
        '_fd_checks': fds,
    }
    return row


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument('--max-videos', type=int, default=0)
    parser.add_argument('--fd-directions', type=int, default=2)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    exp = experiment_from_args(args)
    run_until(exp, 'point', checks=False)
    rows=[]
    for ds in exp.datasets:
        for seed in exp.seeds[ds]:
            _,_,_,chosen,_ = evaluate(exp, ds, seed, cfg.M_PA, 'mof', ones_weights(exp, ds), exact=False)
            for act in exp.units_of(ds):
                info=exp.uinfo[(ds,act)]; model=load_model(exp,ds,act,seed); dataset=make_ds(exp,ds,act,None,False)
                n=len(info['names']); limit=min(n,args.max_videos) if args.max_videos>0 else n
                for vi in range(limit):
                    rows.append(audit_one(exp,ds,act,seed,vi,int(chosen[act][vi]),model,dataset,args.fd_directions))
                del model
            print(f'{exp.label(ds)} seed {seed}: gradient/KKT audit complete',flush=True)
    if not rows: raise RuntimeError('No rows produced')
    out=args.out or exp.out('gradient_kkt_audit.csv')
    os.makedirs(os.path.dirname(os.path.abspath(out)),exist_ok=True)
    for r in rows:
        for key in ('_beta','_nu','_marginal','_fd_checks'):
            import json; r[key]=json.dumps(r[key])
    df=pd.DataFrame(rows); df.to_csv(out,index=False)
    summary=df.groupby(['ds','source'],dropna=False).agg(
        n=('video','count'), inner_kkt_rmse_median=('inner_kkt_rmse','median'),
        inner_kkt_max_median=('inner_kkt_max_abs','median'), outer_kkt_inf_median=('outer_kkt_inf','median'),
        fd_rel_error_median=('fd_rel_error_max','median'), fd_rel_error_p90=('fd_rel_error_max',lambda x:x.quantile(.9)),
        autograd_solver_error_median=('autograd_solver_error_max','median'),
        row_sum_error_max=('row_sum_error','max')).reset_index()
    summary.to_csv(os.path.splitext(out)[0]+'_summary.csv',index=False)
    print(summary.to_string(index=False)); print(f'Saved: {out}')

if __name__=='__main__': main()
