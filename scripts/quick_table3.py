"""Table III-style summary of one dataset (or of all finished datasets with --summary), printed as soon as the dataset
is decoded: published ASOT (Table 1 of Xu & Gould, CVPR 2024), ASOT (lambda = 0.01) and PA-decode decoded by us, best run
and mean over runs (Full protocol, 2-fold selection by MoF as in the paper). Only reads the cache, no new computation of
the grid.

    python scripts/quick_table3.py --datasets FSeval --data-dir data --cache-dir cache --out-dir results_quick
    python scripts/quick_table3.py --summary --data-dir data --cache-dir cache --out-dir results_quick
"""
import argparse
import json
import os

import pandas as pd

import _path  # noqa: F401
from pa_decode import config as cfg
from pa_decode.experiment import add_common_args, experiment_from_args
from pa_decode.pipeline import run_until
from pa_decode.selection import evaluate, ones_weights

PUBLISHED = {'Breakfast': (56.1, 38.3, 18.6), 'YTI': (52.9, 35.1, 24.7), 'FS': (46.2, 37.4, 24.9),
             'FSeval': (59.3, 53.6, 30.1), 'desktop_assembly': (70.4, 68.0, 45.9)}
TABLE3 = {'Breakfast': (58.54, 38.51, 17.67), 'YTI': (52.17, 36.06, 23.34), 'FS': (47.61, 41.48, 26.55),
          'FSeval': (63.08, 56.40, 31.41), 'desktop_assembly': (72.34, 75.63, 51.97)}     # authors' code version
NAMES = {'Breakfast': 'Breakfast', 'YTI': 'YouTube Instr.', 'FS': '50 Salads Mid', 'FSeval': '50 Salads Eval',
         'desktop_assembly': 'Desktop Assembly'}
COMPARABLE = ['Breakfast', 'FS', 'FSeval', 'desktop_assembly']
ORDER = ['Breakfast', 'YTI', 'FS', 'FSeval', 'desktop_assembly']                  # columns of Table III
METHODS = {cfg.M_ASOT: 'ASOT', cfg.M_PA: 'PA-decode'}


def one(args):
    ds = args.datasets
    exp = experiment_from_args(args)
    run_until(exp, 'point', checks=False, verbose=False)
    W = ones_weights(exp, ds)
    rows = []
    for s in exp.seeds[ds]:
        for m, name in METHODS.items():
            a1 = evaluate(exp, ds, s, m, 'mof', W, exact=True)[0]
            rows.append(dict(ds=ds, seed=s, method=name, MoF=a1[0], F1=a1[1], mIoU=a1[2]))
    df = pd.DataFrame(rows)
    out = os.path.join(args.out_dir, ds)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'per_seed.csv'), index=False)
    t = [dict(row='ASOT, published (Table 1 of Xu & Gould)', MoF=PUBLISHED[ds][0], F1=PUBLISHED[ds][1],
              mIoU=PUBLISHED[ds][2], seed=''),
         dict(row="PA-decode, authors' code (Table III, for reference)", MoF=TABLE3[ds][0], F1=TABLE3[ds][1],
              mIoU=TABLE3[ds][2], seed='')]
    best = {}
    for name in METHODS.values():
        q = df[df.method == name]
        b = q.loc[q.MoF.idxmax()]
        best[name] = b
        t.append(dict(row=f'{name}, formula-consistent: best run', MoF=b.MoF, F1=b.F1, mIoU=b.mIoU, seed=int(b.seed)))
        t.append(dict(row=f'{name}, formula-consistent: mean of runs', MoF=q.MoF.mean(), F1=q.F1.mean(),
                      mIoU=q.mIoU.mean(), seed=''))
    t = pd.DataFrame(t)
    t.to_csv(os.path.join(out, 'table.csv'), index=False)
    b = best['PA-decode']
    res = dict(ds=ds, comparable=ds in COMPARABLE, published=PUBLISHED[ds],
               PA_best=dict(seed=int(b.seed), MoF=b.MoF, F1=b.F1, mIoU=b.mIoU),
               PA_above_published_MoF=bool(b.MoF > PUBLISHED[ds][0]))
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(res, f, indent=1)
    show(ds, t, res)


def show(ds, t, res):
    pd.set_option('display.width', 200)
    print(f'\n===== {NAMES[ds]}: MoF / F1 / mIoU =====')
    print(t.round(2).to_string(index=False))
    if res['comparable']:
        print(f"PA-decode (best run, formula-consistent) MoF {res['PA_best']['MoF']:.2f} vs published ASOT "
              f"{res['published'][0]}: {'ABOVE' if res['PA_above_published_MoF'] else 'NOT above'}")
    else:
        print('YouTube Instr.: not compared with the published result (reconstructed labels), as in Table III.')


def summary(args):
    rows = []
    for ds in ORDER:
        f = os.path.join(args.out_dir, ds, 'summary.json')
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        p = r['PA_best']
        rows.append({'dataset': NAMES[ds], 'ASOT published': '{:.1f} / {:.1f} / {:.1f}'.format(*PUBLISHED[ds]),
                     'PA-decode, code (Table III)': '{:.2f} / {:.2f} / {:.2f}'.format(*TABLE3[ds]),
                     'PA-decode, formula-consistent (best run)': f"{p['MoF']:.2f} / {p['F1']:.2f} / {p['mIoU']:.2f}",
                     'MoF above published': '- (not ranked)' if not r['comparable'] else
                     ('yes' if r['PA_above_published_MoF'] else 'no')})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.out_dir, 'table3_formula_consistent.csv'), index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 45)
    print(t.to_string(index=False))
    return len(rows)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument('--summary', action='store_true')
    p.add_argument('--show', action='store_true', help='print the saved result of one dataset')
    a = p.parse_args()
    if a.summary:
        summary(a)
    elif a.show:
        out = os.path.join(a.out_dir, a.datasets)
        show(a.datasets, pd.read_csv(os.path.join(out, 'table.csv')), json.load(open(os.path.join(out, 'summary.json'))))
    else:
        assert a.datasets and ',' not in a.datasets, 'give one dataset with --datasets'
        one(a)


if __name__ == '__main__':
    main()
