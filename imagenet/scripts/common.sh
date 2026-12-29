# Sourced by every script here. Settings come from the environment:
#   DATA      ImageNet train folder (class subfolders)
#   GPUS      e.g. 0,1 (default: CUDA_VISIBLE_DEVICES, else every GPU)
#   COMPILE   1 (default) or 0: torch.compile in training; use 0 on GPUs without Triton support (V100)
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=${GPUS:-${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}}
NGPU=$(tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES" | grep -c .)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
run() { torchrun --standalone --nnodes=1 --nproc_per_node=$NGPU "$@"; }
need_data() { [ -d "${DATA:-}" ] || { echo "set DATA=<imagenet>/train" >&2; exit 1; }; }
