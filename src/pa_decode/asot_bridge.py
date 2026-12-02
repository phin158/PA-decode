"""Import the authors' ASOT code (``mingu6/action_seg_ot``) pinned at commit ``0c4c86b1``.

The repository is expected at ``third_party/action_seg_ot`` (run ``bash setup.sh``) or at the path given by the
environment variable ``ASOT_ROOT``.
"""
import os
import subprocess
import sys

import numpy as np

from .config import ASOT_COMMIT

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASOT_ROOT = os.environ.get('ASOT_ROOT', os.path.join(REPO_ROOT, 'third_party', 'action_seg_ot'))

if not os.path.isdir(os.path.join(ASOT_ROOT, 'src')):
    raise ImportError(f'ASOT code not found at {ASOT_ROOT}. Run `bash setup.sh` or set ASOT_ROOT.')


def asot_commit():
    try:
        return subprocess.check_output(['git', '-C', ASOT_ROOT, 'rev-parse', 'HEAD'],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return 'unknown'


ASOT_HEAD = asot_commit()
if ASOT_HEAD != 'unknown' and not ASOT_HEAD.startswith(ASOT_COMMIT):
    raise ImportError(f'ASOT must be at commit {ASOT_COMMIT}, found {ASOT_HEAD}. Run `bash setup.sh`.')

if os.path.join(ASOT_ROOT, 'src') not in sys.path:
    sys.path.insert(0, os.path.join(ASOT_ROOT, 'src'))

# numpy >= 2 removed random_integers, which the authors' code uses; random_integers(lo, hi, n) == randint(lo, hi + 1, n)
if not hasattr(np.random, 'random_integers'):
    np.random.random_integers = lambda low, high=None, size=None: np.random.randint(low, high + 1, size)

os.environ.setdefault('WANDB_MODE', 'disabled')

import asot  # noqa: E402,F401

# ---------------------------------------------------------------------------------------------------------------------
# "ASOT paper" mode (experiment E7, docs/preregistration_extra.md). Two places where the ASOT paper and the authors'
# code differ can be switched to the paper; the default (1, 1) is the authors' code, used for all main results.
#   PA_GW_SCALE = 2 : weight of the GW term as written in the paper. The code's gradient alpha*Cv T Ca + (1-alpha)*C is
#                     the gradient of (1-alpha)<C,T> + (alpha/2)<Cv T Ca,T>; the paper writes alpha<Cv T Ca,T>, whose
#                     gradient is 2*alpha*Cv T Ca + (1-alpha)*C. asot.grad_fgw is replaced, so the authors' training
#                     (pseudo-labels), the authors' test step and our decoders all use the same convention.
#   PA_TEST_RHO = 0 : no temporal prior rho*R in the cost at test time (the paper only mentions it for the
#                     pseudo-labels of training; the code also adds it at test time).
GW_SCALE = float(os.environ.get('PA_GW_SCALE', '1'))
TEST_RHO = int(os.environ.get('PA_TEST_RHO', '1'))
_grad_fgw_code = asot.grad_fgw


def _grad_fgw(T, cost_matrix, alpha, Cv):
    g = _grad_fgw_code(T, cost_matrix, alpha, Cv)
    if GW_SCALE != 1.:
        g = g + (GW_SCALE - 1.) * alpha * asot.mult_Cv(Cv, T.sum(dim=2, keepdim=True) - T)
    return g


asot.grad_fgw = _grad_fgw


def convention_tag(models=False):
    """'' for the authors' code; otherwise a suffix used in cache file names, so the conventions never mix.
    Trained models only depend on the GW weight (the temporal prior is always used for the pseudo-labels)."""
    t = ''
    if GW_SCALE != 1.:
        t += f'_gw{GW_SCALE:g}'
    if not TEST_RHO and not models:
        t += '_norho'
    return t


def load_training_modules():
    """Modules that need pytorch-lightning / wandb (only for training and evaluation of the unsupervised pipeline)."""
    import metrics as amet
    import train as atrain
    from video_dataset import VideoDataset
    return amet, atrain, VideoDataset
