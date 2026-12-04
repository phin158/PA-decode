"""YTI ground truth: numeric codes + the original mapping.txt are used unchanged (no dataset needed)."""
import os

import numpy as np
import pytest

import _path  # noqa: F401
from pa_decode.config import PAPER
from pa_decode.data import prepare_yti_ground_truth

# code range of each activity in the public release (background = -1)
START = dict(coffee=0, changing_tire=15, cpr=30, jump_car=45, repot=60)


def _raw_release(root, rng, drop_step=None):
    """Tiny copy of the public YTI release: numeric files, *_idt name files (other frame rate), three mapping tables."""
    b = os.path.join(root, 'YTI')
    os.makedirs(os.path.join(b, 'groundTruth'))
    os.makedirs(os.path.join(b, 'mapping'))
    codes = ['-1'] + [str(START[a] + k) for a, K in PAPER['YTI']['acts'].items() for k in range(K)]
    with open(os.path.join(b, 'mapping', 'mapping.txt'), 'w') as f:
        f.write(''.join(f'{c} {c}\n' for c in codes))
    with open(os.path.join(b, 'mapping', 'gtidx2labels.txt'), 'w') as f:      # must be ignored
        f.write(''.join(f'{c} merged_{int(c) // 3}\n' for c in codes))
    dst = os.path.join(root, 'data', 'YTI')
    for a, K in PAPER['YTI']['acts'].items():
        os.makedirs(os.path.join(dst, 'features', a))
        for v in range(2):
            ks = [k for k in range(K) if not (drop_step == a and k == K - 1)]
            seq = []
            for k in ks:
                seq += ['-1'] * int(rng.integers(1, 4)) + [str(START[a] + k)] * int(rng.integers(2, 5))
            name = f'{a}_{v + 1:04d}'
            with open(os.path.join(b, 'groundTruth', name), 'w') as f:
                f.write('\n'.join(seq) + '\n')
            with open(os.path.join(b, 'groundTruth', name + '_idt'), 'w') as f:
                f.write('\n'.join(['bg'] * (10 * len(seq))) + '\n')
            np.save(os.path.join(dst, 'features', a, name + '.npy'), np.zeros((len(seq), 3), np.float32))
    return b, dst


def test_numeric_labels_and_original_mapping_are_kept(tmp_path):
    b, dst = _raw_release(str(tmp_path), np.random.default_rng(0))
    prepare_yti_ground_truth(b, dst)
    out = sorted(os.listdir(os.path.join(dst, 'groundTruth')))
    assert out == sorted(f for f in os.listdir(os.path.join(b, 'groundTruth')) if not f.endswith('_idt'))
    for f in out:                                   # copied byte for byte
        assert open(os.path.join(dst, 'groundTruth', f)).read() == open(os.path.join(b, 'groundTruth', f)).read()
    assert (open(os.path.join(dst, 'mapping', 'mapping.txt')).read()
            == open(os.path.join(b, 'mapping', 'mapping.txt')).read())


def test_old_name_labels_are_replaced(tmp_path):
    b, dst = _raw_release(str(tmp_path), np.random.default_rng(1))
    os.makedirs(os.path.join(dst, 'groundTruth'))
    with open(os.path.join(dst, 'groundTruth', 'coffee_0001'), 'w') as f:    # left by the old pipeline
        f.write('bg\nadd_coffee\n')
    prepare_yti_ground_truth(b, dst)
    assert open(os.path.join(dst, 'groundTruth', 'coffee_0001')).read().split()[0].lstrip('-').isdigit()


def test_wrong_number_of_classes_is_rejected(tmp_path):
    b, dst = _raw_release(str(tmp_path), np.random.default_rng(2), drop_step='cpr')
    with pytest.raises(AssertionError, match='cpr'):
        prepare_yti_ground_truth(b, dst)
