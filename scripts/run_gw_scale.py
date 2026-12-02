"""Experiment E7 (docs/preregistration_extra.md): ASOT implemented as written in the paper instead of the authors' code.

The authors' code solves (1-alpha)<C,T> + (alpha/2)<Cv T Ca, T> + ..., while the ASOT paper writes alpha<Cv T Ca, T>
(and, optionally, the paper does not mention the temporal prior rho*R at test time). All main results use the code.
E7 trains (pseudo-labels) and decodes with the paper formula (environment variables PA_GW_SCALE=2 and, optionally,
PA_TEST_RHO=0; see pa_decode/asot_bridge.py) and compares, as in Table III, PA-decode (best run of each dataset) with
the published ASOT results (Table 1 of Xu & Gould, CVPR 2024).

    PA_GW_SCALE=2 python scripts/train_asot.py --datasets FSeval ...
    PA_GW_SCALE=2 python scripts/decode.py     --datasets FSeval ...
    python scripts/run_gw_scale.py --datasets FSeval --out-dir results_gw ...      # one dataset
    python scripts/run_gw_scale.py --summary --out-dir results_gw ...              # all datasets + E7 verdict
"""
import argparse
import gc
import json
import os

import pandas as pd

import _path  # noqa: F401
from pa_decode import config as cfg
from pa_decode import asot_bridge
from pa_decode.experiment import add_common_args, experiment_from_args
from pa_decode.decode import decode_path
from pa_decode.pipeline import run_until
from pa_decode.selection import evaluate, ones_weights

# Table 1 of Xu & Gould (CVPR 2024), Full protocol: MoF, F1, mIoU
PUBLISHED = {'Breakfast': (56.1, 38.3, 18.6), 'YTI': (52.9, 35.1, 24.7), 'FS': (46.2, 37.4, 24.9),
             'FSeval': (59.3, 53.6, 30.1), 'desktop_assembly': (70.4, 68.0, 45.9)}
# Table III of the paper (PA-decode, authors' code): used to check that GW_SCALE = 1 reproduces the paper
TABLE3 = {'Breakfast': 58.54, 'YTI': 52.17, 'FS': 47.61, 'FSeval': 63.08, 'desktop_assembly': 72.34}
TABLE3_FULL = {'Breakfast': (58.54, 38.51, 17.67), 'YTI': (52.17, 36.06, 23.34), 'FS': (47.61, 41.48, 26.55),
               'FSeval': (63.08, 56.40, 31.41), 'desktop_assembly': (72.34, 75.63, 51.97)}
COMPARABLE = ['Breakfast', 'FS', 'FSeval', 'desktop_assembly']      # YTI labels are reconstructed (not ranked)
NAMES = {'Breakfast': 'Breakfast', 'YTI': 'YouTube Instr.', 'FS': '50 Salads Mid', 'FSeval': '50 Salads Eval',
         'desktop_assembly': 'Desktop Assembly'}
METHODS = {cfg.M_ASOT: 'ASOT', cfg.M_PA: 'PA-decode'}
PAPER_TEST_RHO = int(os.environ.get('PA_TEST_RHO', '1'))           # temporal prior at test time in the paper version


def point(args, ds, scale):
    asot_bridge.GW_SCALE = float(scale)                                # 1: authors' code, 2: paper formula
    asot_bridge.TEST_RHO = 1 if scale == 1 else PAPER_TEST_RHO
    args.datasets = ds
    exp = experiment_from_args(args)
    run_until(exp, 'point', checks=False, verbose=False)
    W = ones_weights(exp, ds)
    rows = []
    for s in exp.seeds[ds]:
        for m, name in METHODS.items():
            a1 = evaluate(exp, ds, s, m, 'mof', W, exact=True)[0]
            rows.append(dict(ds=ds, gw_scale=scale, seed=s, method=name, MoF=a1[0], F1=a1[1], mIoU=a1[2]))
    del exp
    gc.collect()
    return rows


def code_cache_complete(args, ds):
    """True if the decodings of the authors'-code version are all in the cache (otherwise they would be recomputed,
    which takes hours: the code side is then skipped and Table III is used instead)."""
    asot_bridge.GW_SCALE, asot_bridge.TEST_RHO = 1., 1
    args.datasets = ds
    exp = experiment_from_args(args)
    from pa_decode.data import build_units
    build_units(exp, verbose=False)
    ok = all(os.path.exists(decode_path(exp, ds, a, s)) for s in exp.seeds[ds] for a in exp.units_of(ds))
    del exp
    return ok


def table(df, ds):
    """Published ASOT, then ASOT (lambda = 0.01) and PA-decode, best run and mean over runs, for both conventions."""
    rows = [dict(row='ASOT, published (Table 1 of Xu & Gould)', MoF=PUBLISHED[ds][0], F1=PUBLISHED[ds][1],
                 mIoU=PUBLISHED[ds][2], seed='')]
    for sc, lab in [(1, "authors' code"), (2, 'ASOT paper formula')]:
        for name in ['ASOT', 'PA-decode']:
            q = df[(df.gw_scale == sc) & (df.method == name)]
            if not len(q):
                if sc == 1 and name == 'PA-decode':
                    m, f, i = TABLE3_FULL[ds]
                    rows.append(dict(row="PA-decode, authors' code: Table III", MoF=m, F1=f, mIoU=i, seed=''))
                continue
            b = q.loc[q.MoF.idxmax()]
            rows.append(dict(row=f'{name}, {lab}: best run', MoF=b.MoF, F1=b.F1, mIoU=b.mIoU, seed=int(b.seed)))
            rows.append(dict(row=f'{name}, {lab}: mean of runs', MoF=q.MoF.mean(), F1=q.F1.mean(), mIoU=q.mIoU.mean(),
                             seed=''))
    return pd.DataFrame(rows)


def best_pa(df, sc):
    q = df[(df.gw_scale == sc) & (df.method == 'PA-decode')]
    return q.loc[q.MoF.idxmax()]


def compare(args):
    ds = args.datasets
    out = os.path.join(args.out_dir, ds)
    os.makedirs(out, exist_ok=True)
    code_side = code_cache_complete(args, ds)
    if not code_side:
        print(f"NOTE: the authors'-code decodings of {ds} are not in the cache; the code side is not recomputed "
              f"(it would take hours) and the Table III value is used instead.")
    df = pd.DataFrame((point(args, ds, 1) if code_side else []) + point(args, ds, 2))
    df.to_csv(os.path.join(out, 'gw_per_seed.csv'), index=False)
    t = table(df, ds)
    t.to_csv(os.path.join(out, 'gw_table.csv'), index=False)
    b2 = best_pa(df, 2)
    b1 = best_pa(df, 1) if code_side else pd.Series(dict(seed=-1, MoF=TABLE3_FULL[ds][0], F1=TABLE3_FULL[ds][1],
                                                         mIoU=TABLE3_FULL[ds][2]))
    pub = PUBLISHED[ds][0]
    res = dict(ds=ds, comparable=ds in COMPARABLE, published=PUBLISHED[ds],
               PA_best_code=dict(seed=int(b1.seed), MoF=b1.MoF, F1=b1.F1, mIoU=b1.mIoU),
               PA_best_paper_formula=dict(seed=int(b2.seed), MoF=b2.MoF, F1=b2.F1, mIoU=b2.mIoU),
               code_side_computed=code_side,
               code_reproduces_table3=bool(abs(b1.MoF - TABLE3[ds]) < 0.01) if code_side else None,
               above_published_code=bool(b1.MoF > pub), above_published_paper_formula=bool(b2.MoF > pub))
    res['unchanged'] = res['above_published_code'] == res['above_published_paper_formula']
    with open(os.path.join(out, 'gw_compare.json'), 'w') as f:
        json.dump(res, f, indent=1)
    show(ds, t, res)


def show(ds, t, res):
    pd.set_option('display.width', 200)
    print(f'\n===== {NAMES[ds]}: MoF / F1 / mIoU =====')
    print(t.round(2).to_string(index=False))
    if res.get('code_side_computed', True):
        print(f"Check: with the authors' code the best run equals Table III ({TABLE3[ds]:.2f}): "
              f"{'yes' if res['code_reproduces_table3'] else 'NO'}")
    if res['comparable']:
        c, p = res['PA_best_code']['MoF'], res['PA_best_paper_formula']['MoF']
        print(f"PA-decode (best run) vs published ASOT ({res['published'][0]}): code {c:.2f} "
              f"({'above' if res['above_published_code'] else 'below'}), paper formula {p:.2f} "
              f"({'above' if res['above_published_paper_formula'] else 'below'})  ->  conclusion "
              f"{'UNCHANGED' if res['unchanged'] else 'CHANGED'}")
    else:
        print('YouTube Instr.: not compared with the published result (reconstructed labels), as in Table III.')


def summary(args):
    rows = []
    for ds in ['Breakfast', 'YTI', 'FS', 'FSeval', 'desktop_assembly']:       # column order of Table III
        f = os.path.join(args.out_dir, ds, 'gw_compare.json')
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        c, p = r['PA_best_code'], r['PA_best_paper_formula']
        rows.append({'dataset': NAMES[ds], 'ASOT published': '{:.1f} / {:.1f} / {:.1f}'.format(*PUBLISHED[ds]),
                     'PA-decode, code (Table III)': f"{c['MoF']:.2f} / {c['F1']:.2f} / {c['mIoU']:.2f}".replace('nan', '-'),
                     'PA-decode, paper formula': f"{p['MoF']:.2f} / {p['F1']:.2f} / {p['mIoU']:.2f}",
                     'MoF above published (code / formula)': '- (not ranked)' if not r['comparable'] else
                     f"{'yes' if r['above_published_code'] else 'no'} / {'yes' if r['above_published_paper_formula'] else 'no'}"})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.out_dir, 'E7_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 40)
    print(t.to_string(index=False))
    js = [json.load(open(os.path.join(args.out_dir, ds, 'gw_compare.json'))) for ds in COMPARABLE
          if os.path.exists(os.path.join(args.out_dir, ds, 'gw_compare.json'))]
    done = len(js) == len(COMPARABLE)
    res = dict(n_comparable_done=len(js), n_datasets_done=len(rows),
               E7_met=bool(all(r['unchanged'] for r in js)) if done else None,
               changed=[NAMES[r['ds']] for r in js if not r['unchanged']])
    with open(os.path.join(args.out_dir, 'E7_results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument('--summary', action='store_true')
    p.add_argument('--show', action='store_true', help='print the saved result of one dataset (no computation)')
    a = p.parse_args()
    if a.summary:
        summary(a)
    elif a.show:
        out = os.path.join(a.out_dir, a.datasets)
        show(a.datasets, pd.read_csv(os.path.join(out, 'gw_table.csv')), json.load(open(os.path.join(out, 'gw_compare.json'))))
    else:
        assert a.datasets and ',' not in a.datasets, 'give one dataset with --datasets'
        compare(a)


if __name__ == '__main__':
    main()
