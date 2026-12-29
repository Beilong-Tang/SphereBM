#!/bin/bash
# Sample 50k class-balanced images with the EMA weights and evaluate them -> samples/<name>.npz, samples/<name>_adm.txt
#   bash scripts/sample.sh <config name> [CFG scale]
# SphereBM uses its reverse SDE and RJF / SLERP the ODE. Steps: 50 for DINOv2, 250 for VA-VAE, as in the paper.
# Variables: STEPS MODE(SDE|ODE) CKPT NUM BS(per GPU) SEED OUT EVAL(1|0), and for RJF's autoguidance
#   GUIDE_CKPT=<epoch-20 checkpoint> with the scale as second argument.
source "$(dirname "$0")/common.sh"
NAME=${1:?usage: sample.sh <config name> [scale]}
SCALE=${2:-1.0}
[[ $NAME == *spherebm ]] && MODE=${MODE:-SDE} || MODE=${MODE:-ODE}
[[ $NAME == vavae_* ]] && STEPS=${STEPS:-250} || STEPS=${STEPS:-50}
CKPT=${CKPT:-runs/$NAME/checkpoints/ep-last.pt}
[ -f "$CKPT" ] || { echo "no checkpoint $CKPT" >&2; exit 1; }
GUIDE=(--guidance-method cfg --guidance-scale "$SCALE"); TAG=cfg$SCALE
if [ -n "${GUIDE_CKPT:-}" ]; then
    GUIDE=(--guidance-method autoguidance --guidance-scale "$SCALE" --guide-ckpt "$GUIDE_CKPT"); TAG=ag$SCALE
fi
export SAVE_FOLDER=${OUT:-${NAME}_${MODE}${STEPS}_${TAG}}
# Decode radius 45.10 is RJF's sampling default and what every DINOv2 number in the paper uses (the tokens themselves
# have norm sqrt(768) = 27.71). It has no effect for VA-VAE: SphericalVAE.decode re-projects to sqrt(32).
run src/sample.py --config "configs/$NAME.yaml" --ckpt "$CKPT" --mode "$MODE" --num-steps "$STEPS" \
    --num-fid-samples "${NUM:-50000}" --per-proc-batch-size "${BS:-125}" --global-seed "${SEED:-0}" \
    --default-radius "${RADIUS:-45.10}" --label-sampling "${LABELS:-equal}" --precision fp32 --sample-dir samples "${GUIDE[@]}"
[ "${EVAL:-1}" = 1 ] && bash scripts/eval_adm.sh "samples/$SAVE_FOLDER.npz" || [ "${EVAL:-1}" = 0 ]
