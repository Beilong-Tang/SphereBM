#!/bin/bash
# Train one generator. Resumes from the latest checkpoint in runs/<config name>.
#   DATA=<imagenet>/train bash scripts/train.sh dinov2_b_spherebm      # or dinov2_b_rjf, dinov2_xl_spherebm, dinov2_xl_rjf
#   bash scripts/train.sh vavae_spherebm                               # or vavae_slerp; needs scripts/vavae_stage1.sh
# The global batch size is fixed by the config (DINOv2 1024, VA-VAE 256). Paper runs: DiT-B DINOv2 on 2 H200,
# DiT-XL on 4 H200 (grad_accum_steps 2), VA-VAE on 1 H200 (GPUS=0). With less memory raise training.grad_accum_steps.
source "$(dirname "$0")/common.sh"
NAME=${1:?usage: train.sh <config name>}
if [[ $NAME == vavae_* ]]; then
    LATENTS=${LATENTS:-cache/vavae_latents}
    grep -q '"complete": true' "$LATENTS/meta.json" || { echo "no complete latent cache in $LATENTS" >&2; exit 1; }
    SRC=(--latent-path "$LATENTS")
else
    need_data; SRC=(--data-path "$DATA")
fi
COMPILE_ARG=(); [ "${COMPILE:-1}" = 1 ] && COMPILE_ARG=(--compile)
EXPERIMENT_NAME=$NAME run src/train.py --config "configs/$NAME.yaml" "${SRC[@]}" --results-dir runs --precision fp32 \
    "${COMPILE_ARG[@]}" "${@:2}"
