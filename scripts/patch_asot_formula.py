#!/usr/bin/env python3
"""Apply the minimal FGW/entropy formula-consistency patch to the pinned ASOT checkout.

The patch is deliberately strict: it only changes the known upstream implementation and
fails loudly if the pinned source has unexpected contents.
"""
from pathlib import Path
import sys


def patch_file(path: Path) -> None:
    text = path.read_text()
    original = text

    old_grad = '''def grad_fgw(T, cost_matrix, alpha, Cv):\n    T_Ck = T.sum(dim=2, keepdim=True) - T\n    return alpha * mult_Cv(Cv, T_Ck) + (1. - alpha) * cost_matrix'''
    new_grad = '''def grad_fgw(T, cost_matrix, alpha, Cv):\n    T_Ck = T.sum(dim=2, keepdim=True) - T\n    return 2.0 * alpha * mult_Cv(Cv, T_Ck) + (1.0 - alpha) * cost_matrix'''
    if old_grad in text:
        text = text.replace(old_grad, new_grad, 1)
    elif new_grad not in text:
        raise RuntimeError(f'Unexpected grad_fgw implementation in {path}')

    old_entropy_grad = '''def grad_entropy(T, eps):\n    return - torch.log(T + 1e-12) * eps'''
    new_entropy_grad = '''def grad_entropy(T, eps):\n    return -eps * (torch.log(T + 1e-12) + 1.0)'''
    if old_entropy_grad in text:
        text = text.replace(old_entropy_grad, new_entropy_grad, 1)
    elif new_entropy_grad not in text:
        raise RuntimeError(f'Unexpected grad_entropy implementation in {path}')

    old_entropy = '''def entropy(T, eps=1e-10):\n    return (-T * torch.log(T + eps) + T).sum(dim=(1, 2))'''
    new_entropy = '''def entropy(T, eps=1e-10):\n    return (-T * torch.log(T + eps)).sum(dim=(1, 2))'''
    if old_entropy in text:
        text = text.replace(old_entropy, new_entropy, 1)
    elif new_entropy not in text:
        raise RuntimeError(f'Unexpected entropy implementation in {path}')

    old_obj = '''    # FGW stuff\n    Cv = construct_Cv_filter(N, radius, dev)\n    fgw_obj = (grad_fgw(T_mask, cost_matrix, alpha, Cv) * T_mask).sum(dim=(1, 2))'''
    new_obj = '''    # FGW objective: keep the KOT and GW terms at their stated coefficients.\n    Cv = construct_Cv_filter(N, radius, dev)\n    T_Ca = T_mask.sum(dim=2, keepdim=True) - T_mask\n    gw_obj = (mult_Cv(Cv, T_Ca) * T_mask).sum(dim=(1, 2))\n    kot_obj = (cost_matrix * T_mask).sum(dim=(1, 2))\n    fgw_obj = (1.0 - alpha) * kot_obj + alpha * gw_obj'''
    if old_obj in text:
        text = text.replace(old_obj, new_obj, 1)
    elif new_obj not in text:
        raise RuntimeError(f'Unexpected FGW objective implementation in {path}')

    old_total = '''    # objective\n    obj = 0.5 * fgw_obj + ub + entr'''
    new_total = '''    # objective\n    obj = fgw_obj + ub + entr'''
    if old_total in text:
        text = text.replace(old_total, new_total, 1)
    elif new_total not in text:
        raise RuntimeError(f'Unexpected objective scaling in {path}')

    if text != original:
        path.write_text(text)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit('Usage: patch_asot_formula.py PATH_TO_ACTION_SEG_OT')
    root = Path(sys.argv[1]).resolve()
    candidates = [root / 'src' / 'asot.py', root / 'examples' / 'asot.py']
    found = 0
    for path in candidates:
        if path.is_file():
            patch_file(path)
            found += 1
            print(f'Patched/verified: {path}')
    if not (root / 'src' / 'asot.py').is_file():
        raise SystemExit(f'ASOT source not found under {root}')
    print(f'ASOT formula patch verified in {found} file(s).')


if __name__ == '__main__':
    main()
