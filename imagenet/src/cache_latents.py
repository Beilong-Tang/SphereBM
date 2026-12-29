"""Encode an ImageFolder once with a frozen stage-1 encoder and store the latents (and their flips).

    torchrun --standalone --nproc_per_node=N src/cache_latents.py \
        --config configs/vavae_spherebm.yaml \
        --data-path <imagenet>/train --out cache/vavae_latents

Uses the config's stage_1 (must have encode_standardized, e.g. stage1.vavae.SphericalVAE). Stores the
standardised posterior mode, not projected, as float16 [N, 2, C, H, W] (see utils/latent_data.py). Every rank
writes its own rows of one memory-mapped .npy, so the run can be restarted: rows already marked done are skipped.
ImageNet-1k train with VA-VAE f16d32: 1,281,167 x 2 x 32 x 16 x 16 x 2 bytes = 42 GB.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from utils.model_utils import instantiate_from_config
from utils.train_utils import center_crop_arr


class Indexed(Dataset):
    def __init__(self, ds, idx):
        self.ds, self.idx = ds, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        i = int(self.idx[j])
        x, _ = self.ds[i]
        return x, i


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data-path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=256, help="per GPU")
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--limit", type=int, default=None, help="encode only the first N images (smoke test)")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)

    cfg = OmegaConf.load(args.config)
    stage1 = instantiate_from_config(cfg.stage_1).to(device).eval()
    ds = ImageFolder(args.data_path, transform=transforms.Compose([
        transforms.Lambda(lambda im: center_crop_arr(im, args.image_size)),
        transforms.ToTensor(),
    ]))
    N = len(ds) if args.limit is None else min(args.limit, len(ds))
    with torch.no_grad():
        C, H, W = stage1.encode_standardized(torch.zeros(1, 3, args.image_size, args.image_size, device=device)).shape[1:]

    os.makedirs(args.out, exist_ok=True)
    lat_path, done_path = os.path.join(args.out, "latents.npy"), os.path.join(args.out, "done.npy")
    if rank == 0:
        if not os.path.exists(lat_path):
            np.lib.format.open_memmap(lat_path, mode="w+", dtype=np.float16, shape=(N, 2, C, H, W)).flush()
            np.lib.format.open_memmap(done_path, mode="w+", dtype=np.bool_, shape=(N,)).flush()
        np.save(os.path.join(args.out, "labels.npy"), np.asarray(ds.targets[:N], dtype=np.int64))
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump({"complete": False, "N": N, "shape": [2, C, H, W], "config": args.config,
                       "stage_1": OmegaConf.to_container(cfg.stage_1), "data_path": args.data_path,
                       "image_size": args.image_size, "classes": ds.classes}, f)
    dist.barrier()
    lat = np.load(lat_path, mmap_mode="r+")
    done = np.load(done_path, mmap_mode="r+")
    assert lat.shape == (N, 2, C, H, W), f"existing cache has shape {lat.shape}, expected {(N, 2, C, H, W)}"

    todo = np.nonzero(~np.asarray(done))[0]
    mine = todo[rank::world]
    loader = DataLoader(Indexed(ds, mine), batch_size=args.batch_size, num_workers=args.num_workers,
                        pin_memory=True, shuffle=False)
    if rank == 0:
        print(f"{N} images, {len(todo)} to encode on {world} GPUs, latent {C}x{H}x{W} -> {lat_path}", flush=True)
    t0, n = time.time(), 0
    sq = torch.zeros(C, device=device, dtype=torch.float64)
    norm_sum, norm_sq = torch.zeros((), device=device, dtype=torch.float64), torch.zeros((), device=device, dtype=torch.float64)
    with torch.no_grad():
        for it, (x, idx) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            z = stage1.encode_standardized(torch.cat([x, x.flip(3)]))          # [2B, C, H, W]
            z0, z1 = z.chunk(2)
            out = torch.stack([z0, z1], 1).half().cpu().numpy()
            idx = idx.numpy()
            order = np.argsort(idx)                                            # memmap writes in index order
            lat[idx[order]] = out[order]
            done[idx[order]] = True
            r = z0.float().norm(dim=1)                                         # per-token radius, standardised
            norm_sum += r.sum().double(); norm_sq += (r.double() ** 2).sum()
            sq += (z0.double() ** 2).mean(dim=(0, 2, 3)) * len(z0)
            n += len(x)
            if rank == 0 and it % 50 == 0:
                rate = n * world / max(time.time() - t0, 1e-6)
                print(f"[{it}/{len(loader)}] {rate:.0f} img/s, ETA {(len(mine) - n) * world / max(rate, 1e-6) / 60:.1f} min", flush=True)
    lat.flush(); done.flush()
    stats = torch.stack([norm_sum, norm_sq, torch.tensor(float(n), device=device, dtype=torch.float64)])
    dist.all_reduce(stats); dist.all_reduce(sq)
    dist.barrier()
    if rank == 0:
        all_done = bool(np.load(done_path, mmap_mode="r").all())
        with open(os.path.join(args.out, "meta.json")) as f:
            meta = json.load(f)
        if stats[2] > 0:
            m = stats[0] / stats[2] / (H * W)
            v = stats[1] / stats[2] / (H * W) - m ** 2
            meta["token_radius_mean"] = float(m)
            meta["token_radius_cv"] = float(v.clamp_min(0).sqrt() / m)
            meta["token_radius_over_sqrt_d"] = float(m / math.sqrt(C))
            meta["channel_second_moment"] = (sq / stats[2]).tolist()
        meta["complete"] = all_done
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump(meta, f)
        print(f"done: complete={all_done}, token radius / sqrt(d) = {meta.get('token_radius_over_sqrt_d')}, "
              f"CV = {meta.get('token_radius_cv')}  (paper, VA-VAE: 0.95, 0.16)", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
