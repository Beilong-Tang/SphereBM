#!/bin/bash
# Pretrained stage-1 weights and the ADM evaluator -> models/, adm_eval/. (DINOv2-B itself is fetched by transformers.)
source "$(dirname "$0")/common.sh"
hf download nyu-visionx/RAE-collections --include "decoders/dinov2/wReg_base/ViTXL_n08/*" --local-dir models   # Table 3
hf download hustvl/vavae-imagenet256-f16d32-dinov2 vavae-imagenet256-f16d32-dinov2.pt latents_stats.pt \
    --local-dir models/vavae                                                                                    # Table 2
mkdir -p adm_eval && cd adm_eval
curl -fLO https://raw.githubusercontent.com/openai/guided-diffusion/main/evaluations/evaluator.py
sed -i 's/np\.bool)/bool)/g' evaluator.py       # np.bool was removed in NumPy 1.24
curl -fLO https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz
