#!/bin/bash
# Additional analyses reported in the thesis (pre-registered in docs/preregistration_extra.md). Run after
# run_unsupervised.sh; they only read the cache of the main experiment (nothing is trained again).
# Usage: bash run_extra.sh                  # E3, E8, E9-E12
#        bash run_extra.sh E3,E9            # a subset
set -e
PARTS=${1:-E3,E8,E9,E10,E11,E12}
ARGS="--data-dir data --cache-dir cache --out-dir results"
if [[ ,$PARTS, == *,E3,* ]]; then
    python scripts/run_extra_analyses.py $ARGS --parts E3          # post-hoc baseline (Table 5.4)
fi
if [[ ,$PARTS, == *,E8,* ]]; then
    python scripts/mechanism_f1_miou.py $ARGS                      # F1 / mIoU of the mechanism table (Table 5.3)
fi
TE=$(echo $PARTS | tr ',' '\n' | grep -E '^E(9|1[0-2])$' | paste -sd, || true)
if [ -n "$TE" ]; then
    python scripts/thesis_extra.py $ARGS --parts $TE               # Table 4.1, Table 5.5, YTI background, decoding cost
fi
