#!/bin/bash
# ADM suite (FID, sFID, IS, precision, recall) of a sample .npz -> <name>_adm.txt next to it.
#   bash scripts/eval_adm.sh samples/<name>.npz
# Needs TensorFlow. If it lives in another environment: ADM_PYTHON=/path/to/env/bin/python. ADM_DIR (default adm_eval)
# holds evaluator.py and VIRTUAL_imagenet256_labeled.npz (scripts/download.sh).
# ADM_CPU=1 runs it on the CPU, for machines whose driver is too old for TensorFlow's CUDA.
source "$(dirname "$0")/common.sh"
NPZ=$(realpath "${1:?usage: eval_adm.sh samples/<name>.npz}")
[ "${ADM_CPU:-0}" = 1 ] && export CUDA_VISIBLE_DEVICES=""
cd "${ADM_DIR:-adm_eval}"
TF_FORCE_GPU_ALLOW_GROWTH=true "${ADM_PYTHON:-python}" evaluator.py VIRTUAL_imagenet256_labeled.npz "$NPZ" 2>&1 \
    | tee "${NPZ%.npz}_adm.txt"
grep -q "^FID" "${NPZ%.npz}_adm.txt" || { echo "evaluation failed" >&2; exit 1; }
