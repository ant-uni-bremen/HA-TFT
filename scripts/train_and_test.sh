#!/usr/bin/env bash
# Trains HA-TFT, MO-TFT and the six horizon-specific TFTs on your series files with one seed, then tests them.
# Networks that are already trained are skipped, so the script can be restarted.
#
# Usage:  bash scripts/train_and_test.sh <train> <val> <test> <out_dir> [seed] [extra options of hatft.train]
#         e.g. bash scripts/train_and_test.sh train.npz val.npz test.npz runs 0 --L 300
#         PYTHON=/path/to/python bash scripts/train_and_test.sh ...
set -euo pipefail
TRAIN=${1:?usage: train_and_test.sh <train> <val> <test> <out_dir> [seed] [options]}
VAL=${2:?usage: train_and_test.sh <train> <val> <test> <out_dir> [seed] [options]}
TEST=${3:?usage: train_and_test.sh <train> <val> <test> <out_dir> [seed] [options]}
OUT=${4:?usage: train_and_test.sh <train> <val> <test> <out_dir> [seed] [options]}
SEED=${5:-0}
shift $(( $# < 5 ? $# : 5 ))
PY=${PYTHON:-python}
HSET="1 2 4 6 8 10"

train() { "$PY" -m hatft.train --train "$TRAIN" --val "$VAL" --out "$OUT" --seed "$SEED" "$@"; }

train --kind ha_tft "$@"
train --kind mo_tft "$@"
for h in $HSET; do
  train --kind spec_tft --h "$h" "$@"
done

"$PY" -m hatft.test --model "$OUT/ha_tft__uniform__seed$SEED" --data "$TEST"
"$PY" -m hatft.test --model "$OUT/mo_tft__seed$SEED" --data "$TEST"
for h in $HSET; do
  "$PY" -m hatft.test --model "$OUT/spec_tft__h${h}__seed$SEED" --data "$TEST"
done
