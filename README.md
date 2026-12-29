# SphereBM: spherical Brownian diffusion with accurate scores

Code for the three main experiments of the paper.

| Paper | Data | Sphere | Methods | Folder |
|---|---|---|---|---|
| Table 1 | vMF mixtures | S^5, S^10, S^20 | approximate DSM, SSM, **SphereBM** | `toy/` (JAX) |
| Table 2 | ImageNet 256, spherical VA-VAE latents | S^31 | SLERP, **SphereBM** | `imagenet/` (PyTorch) |
| Table 3 | ImageNet 256, DINOv2 tokens | S^767 | RJF, **SphereBM** | `imagenet/` (PyTorch) |

The two folders need separate environments and share no code: each keeps the implementation that produced its numbers.

## Where the method is

| Paper | `toy/riemannian_score_sde/` | `imagenet/src/stage2/transport/sphere_bm.py` |
|---|---|---|
| Lineage-count table (Alg. 1) | `exact_sphere_tables.py` | `ancestral_pmf`, `M_law`, `SphereLevels` |
| One-step sample (Prop. 1) | `exact_sphere.py: sample_with_score` | `SphereLevels.q_sample` |
| Conditional score (Prop. 3) | `exact_sphere.py: expected_M` | `SphereLevels.score_coef` |
| Training loss | `losses.py: get_exact_dsm_loss_fn` | `SphereBMTransport.training_losses` |
| Reverse SDE / pf-ODE | – (likelihood ODE: `score_sde/likelihood.py`) | `SphereBMTransport.sampler` |

Baselines: `losses.py: get_dsm_loss_fn` (approximate DSM) and `get_ism_loss_fn` (SSM); SLERP and RJF are
`path_type: Spherical` in `imagenet/src/stage2/transport/transport.py`, without and with RJF's Jacobi weight
(`jacobi_weight`).

## Table 1: vMF mixtures

```bash
cd toy
python3.9 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
export PYTHONPATH=$PWD GEOMSTATS_BACKEND=jax XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/test_exact_sphere_nd.py 5 10 20               # checks the sampler and the score
python scripts/run_table1.py --gpus 0 1 2 3 --per-gpu 4      # 45 runs: 3 methods x 3 spheres x 5 seeds
python scripts/run_table1.py --collect                       # KL table
```

One run: `python main.py experiment=sn_vmf manifold.dim=5 model=exact_rsgm seed=0`. The baselines are `model=rsgm`
(approximate DSM) and `model=rsgm loss=ssm`.

## Tables 2 and 3: ImageNet

```bash
cd imagenet
conda create -n spherebm python=3.10 -y && conda activate spherebm
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
bash scripts/download.sh                    # RAE decoder, VA-VAE, ADM evaluator
export DATA=/path/to/imagenet/train
```

The ADM evaluator needs TensorFlow; if it is in another environment, set `ADM_PYTHON=/path/to/that/python`.
If TensorFlow cannot use the GPUs, set `ADM_CPU=1`.
Each `sample.sh` call draws 50k images and writes `samples/<name>_adm.txt`.

**Table 2, spherical VA-VAE latents (250 steps)**

```bash
bash scripts/vavae_stage1.sh                                 # latent cache (42 GB) + decoder fine-tuning
GPUS=0 bash scripts/train.sh vavae_slerp
GPUS=0 bash scripts/train.sh vavae_spherebm

bash scripts/sample.sh vavae_slerp                           # FID 16.23
bash scripts/sample.sh vavae_spherebm                        # FID 14.13
bash scripts/sample.sh vavae_slerp 1.5                       # FID  4.89
bash scripts/sample.sh vavae_spherebm 1.5                    # FID  4.14
```

**Table 3, DINOv2 tokens (50 steps)**

```bash
bash scripts/train.sh dinov2_b_spherebm                      # 200 epochs
bash scripts/train.sh dinov2_xl_spherebm                     # 80 epochs

bash scripts/sample.sh dinov2_b_spherebm                     # FID 4.55
bash scripts/sample.sh dinov2_b_spherebm 1.25                # FID 3.20
bash scripts/sample.sh dinov2_xl_spherebm                    # FID 2.98
bash scripts/sample.sh dinov2_xl_spherebm 1.1                # FID 2.69
```

The RJF rows of Table 3 are the numbers published by RJF. To train and sample RJF here, use `dinov2_b_rjf` or
`dinov2_xl_rjf`; its guidance is autoguidance with an epoch-20 guide:

```bash
bash scripts/train.sh dinov2_b_rjf
bash scripts/sample.sh dinov2_b_rjf                          # our run: FID 5.16 (published 4.95)
GUIDE_CKPT=runs/dinov2_b_rjf/checkpoints/ep-0000020.pt bash scripts/sample.sh dinov2_b_rjf 1.6
```

An existing checkpoint can be sampled with `CKPT=/path/to/ep-last.pt bash scripts/sample.sh <config>`.

## Settings that are easy to miss

- **Decode radius.** DINOv2 samples are scaled to 45.10 before decoding (RJF's default), although the tokens have norm
  sqrt(768) = 27.71. Every DINOv2 number in the paper uses 45.10.
- **VA-VAE noise schedule.** The VA-VAE runs use time shift k = 1; the DINOv2 runs use k = sqrt(48). The shift is
  sqrt(`time_dist_shift_dim` / `time_dist_shift_base`) in the config.
- **Precision of the toy tables.** `toy/` uses 150 digits and switches to the normal approximation at mean 200;
  `imagenet/` uses 80 digits and switches at mean 50.
- **DiT-XL.** The paper's run was trained to epoch 74 with 4 GPUs and `grad_accum_steps: 2`, then resumed to epoch 80 on
  8 GPUs with `grad_accum_steps: 16`; the global batch size was 1024 throughout.
- **V100 GPUs.** Use `COMPILE=0` for training.

## Sources

- `toy/` is reduced from [riemannian-score-sde](https://github.com/oxcsml/riemannian-score-sde), with the JAX fork of
  [geomstats](https://github.com/oxcsml/geomstats) vendored (MIT, `toy/geomstats/LICENSE.md`).
- `imagenet/` is reduced from the [RJF](https://arxiv.org/abs/2602.10099) code, which builds on
  [RAE](https://github.com/bytetriper/RAE), [SiT](https://github.com/willisma/SiT) and
  [LightningDiT](https://github.com/hustvl/LightningDiT).
