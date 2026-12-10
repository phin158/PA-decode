"""Helpers shared by the figure scripts (scripts/make_asot_style_figures.py, scripts/thesis_extra.py)."""
import numpy as np

from .metrics import hungarian

SHORT = {'FSeval': '50 Salads (Eval)', 'FS': '50 Salads (Mid)', 'desktop_assembly': 'Desktop Assembly',
         'Breakfast': 'Breakfast', 'YTI': 'YouTube Instr.'}
PAPER_RC = {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Nimbus Roman', 'DejaVu Serif'],
            'mathtext.fontset': 'stix', 'font.size': 7}


def per_video_mof(exp, ds, a, s, chosen):
    run = exp.dec[(ds, a, s)]
    nv = len(chosen)
    M = run['conf'][chosen, np.arange(nv)].sum(0)
    pr, gl = hungarian(M)
    acc = np.array([run['conf'][chosen[v], v][pr, gl].sum() / max(run['conf'][chosen[v], v].sum(), 1) for v in range(nv)])
    return acc, (pr, gl)


def to_gt_colors(pred, gt, pr, gl, C):
    """cluster -> index of the matched GT class (its colour); unmatched cluster = C (grey); excluded frame = C+1 (white)."""
    k2c = {int(k): int(c) for k, c in zip(pr, gl)}
    out = np.array([k2c.get(int(p), C) for p in np.asarray(pred).astype(int)])
    out[np.asarray(gt) < 0] = C + 1
    return out
