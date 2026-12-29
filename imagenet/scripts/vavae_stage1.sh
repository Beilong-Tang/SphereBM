#!/bin/bash
# Stage 1 for the spherical VAE (Table 2). Both steps resume.
#   1. cache the frozen VA-VAE encoder's latents, image + flip (42 GB)  -> cache/vavae_latents
#   2. fine-tune the decoder on sphere-projected latents, 5 epochs      -> models/vavae_sphere/decoder.pt
#   DATA=<imagenet>/train bash scripts/vavae_stage1.sh
source "$(dirname "$0")/common.sh"
need_data
LATENTS=${LATENTS:-cache/vavae_latents}
if ! grep -q '"complete": true' "$LATENTS/meta.json" 2>/dev/null; then
    run src/cache_latents.py --config configs/vavae_decoder.yaml --data-path "$DATA" --out "$LATENTS" \
        --batch-size ${CACHE_BS:-256}
fi
run src/train_stage1_vae.py --config configs/vavae_decoder.yaml --data-path "$DATA" \
    --results-dir models/vavae_sphere --precision bf16
