"""Fine-tune the VA-VAE decoder on sphere-projected latents (Meral et al. 2026, Sec. 3.3).

The encoder is frozen and every latent token is projected to S^{d-1}(sqrt d) (stage1.vavae.SphericalVAE with
project: true). Only post_quant_conv + decoder and the discriminator are trained, with the original VA-VAE
reconstruction losses minus the KL (and minus the DINOv2 alignment, which has no gradient with a frozen encoder):

    L_G = l1_weight |x - x_rec| + perceptual_weight LPIPS(x, x_rec) + lambda_adapt disc_weight (-D(x_rec))
    L_D = hinge(D(x), D(x_rec))

lambda_adapt = |grad_last L_rec| / |grad_last L_gan| at the decoder's conv_out (taming's adaptive weight).
The PatchGAN discriminator and LPIPS start from the weights stored in the VA-VAE checkpoint (loss.*).
project: false gives the paper's FT-vanilla control (same recipe, no projection).

    torchrun --standalone --nproc_per_node=2 src/train_stage1_vae.py \
        --config configs/vavae_decoder.yaml --data-path <imagenet>/train \
        --results-dir models/vavae_sphere --precision bf16

Writes <results-dir>/decoder.pt (decoder + post_quant_conv, what stage_1.params.pretrained_decoder_path takes),
checkpoints/last.pt (resumable), recon/*.png and log.txt.
"""
import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.utils import save_image

from disc.gan_loss import hinge_d_loss
from torchvision import models

from disc.lpips import LPIPS, NetLinLayer, ScalingLayer
from stage1.vavae import load_vavae_state
from utils.model_utils import instantiate_from_config
from utils.train_utils import center_crop_arr


# ---------------------------------------------------------------- losses' networks --
class NLayerDiscriminator(nn.Module):
    """PatchGAN discriminator (pix2pix / taming-transformers), the layout of VA-VAE's loss.discriminator."""

    def __init__(self, input_nc=3, ndf=64, n_layers=3):
        super().__init__()
        kw, padw = 4, 1
        seq = [nn.Conv2d(input_nc, ndf, kw, 2, padw), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers):
            prev, mult = mult, min(2 ** n, 8)
            seq += [nn.Conv2d(ndf * prev, ndf * mult, kw, 2, padw, bias=False), nn.BatchNorm2d(ndf * mult),
                    nn.LeakyReLU(0.2, True)]
        prev, mult = mult, min(2 ** n_layers, 8)
        seq += [nn.Conv2d(ndf * prev, ndf * mult, kw, 1, padw, bias=False), nn.BatchNorm2d(ndf * mult),
                nn.LeakyReLU(0.2, True), nn.Conv2d(ndf * mult, 1, kw, 1, padw)]
        self.main = nn.Sequential(*seq)

    def forward(self, x):
        return self.main(x)


class TamingVGG16(nn.Module):
    """VGG16 feature slices with taming's module names (slice2.5, slice3.10, ...), the keys of VA-VAE's LPIPS."""

    def __init__(self):
        super().__init__()
        features = models.vgg16(weights=None).features
        for i, (a, b) in enumerate([(0, 4), (4, 9), (9, 16), (16, 23), (23, 30)], start=1):
            sl = nn.Sequential()
            for x in range(a, b):
                sl.add_module(str(x), features[x])
            setattr(self, f"slice{i}", sl)

    def forward(self, x):
        out = []
        for i in range(1, 6):
            x = getattr(self, f"slice{i}")(x)
            out.append(x)
        return out


class CkptLPIPS(LPIPS):
    """LPIPS (VGG16 + linear heads) with every weight taken from a state dict, so nothing is downloaded."""

    def __init__(self, state: dict):
        nn.Module.__init__(self)
        self.scaling_layer = ScalingLayer()
        self.chns = [64, 128, 256, 512, 512]
        self.net = TamingVGG16()
        for i, c in enumerate(self.chns):
            setattr(self, f"lin{i}", NetLinLayer(c, use_dropout=True))
        self.load_state_dict(state, strict=True)
        self.requires_grad_(False)


def sub_state(sd: dict, prefix: str) -> dict:
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


class DecodeOnly(nn.Module):
    """What DDP wraps: the trainable part (post_quant_conv + decoder) as a module whose forward decodes."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, z):
        return self.vae.decode(z)


class SkipSampler(Sampler):
    """The base (distributed) sampler's order for this epoch, minus its first `skip` indices (mid-epoch resume)."""

    def __init__(self, base, skip):
        self.base, self.skip = base, skip

    def __iter__(self):
        return iter(list(iter(self.base))[self.skip:])

    def __len__(self):
        return len(self.base) - self.skip


def adaptive_weight(rec_loss, g_loss, last_layer, max_w=1e4):
    g_rec = torch.autograd.grad(rec_loss, last_layer, retain_graph=True)[0]
    g_gan = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
    return (g_rec.norm() / (g_gan.norm() + 1e-4)).clamp(0.0, max_w).detach()


# ---------------------------------------------------------------- main --
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data-path", required=True)
    p.add_argument("--results-dir", required=True)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--max-steps", type=int, default=None, help="stop after this many steps (smoke test)")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)

    cfg = OmegaConf.load(args.config)
    tr = OmegaConf.to_container(cfg.training, resolve=True)
    lc = OmegaConf.to_container(cfg.loss, resolve=True)
    torch.manual_seed(int(tr.get("global_seed", 0)) * world + rank)

    os.makedirs(os.path.join(args.results_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.results_dir, "recon"), exist_ok=True)
    logf = open(os.path.join(args.results_dir, "log.txt"), "a") if rank == 0 else None

    def log(msg):
        if rank == 0:
            print(msg, flush=True)
            logf.write(msg + "\n"); logf.flush()

    if rank == 0:
        OmegaConf.save(cfg, os.path.join(args.results_dir, "config.yaml"))

    # models
    vae = instantiate_from_config(cfg.stage_1).to(device)
    vae.encoder.eval(); vae.quant_conv.eval()
    vae.decoder.train(); vae.post_quant_conv.train()
    full = load_vavae_state(cfg.stage_1.params.ckpt_path)
    disc = NLayerDiscriminator().to(device)
    if lc.get("init_disc_from_ckpt", True):
        disc.load_state_dict(sub_state(full, "loss.discriminator."), strict=True)
    lpips = CkptLPIPS(sub_state(full, "loss.perceptual_loss.")).to(device).eval()
    del full
    G = DDP(DecodeOnly(vae), device_ids=[device.index], broadcast_buffers=False)
    # BatchNorm running stats stay per rank (D is only used in train mode); broadcasting them before the second
    # forward of the D step would overwrite buffers the first forward's backward still needs.
    D = DDP(disc, device_ids=[device.index], broadcast_buffers=False)
    last_layer = vae.decoder.conv_out.weight
    g_params = [p_ for p_ in vae.parameters() if p_.requires_grad]
    log(f"trainable decoder params {sum(p_.numel() for p_ in g_params) / 1e6:.2f}M, "
        f"disc params {sum(p_.numel() for p_ in disc.parameters()) / 1e6:.2f}M, project={vae.project}")

    betas = tuple(tr.get("betas", (0.5, 0.9)))
    opt_g = torch.optim.Adam(g_params, lr=float(tr["lr"]), betas=betas)
    opt_d = torch.optim.Adam(disc.parameters(), lr=float(tr.get("disc_lr", tr["lr"])), betas=betas)

    # data
    gbs = int(tr["global_batch_size"])
    assert gbs % world == 0
    bs = gbs // world
    ds = ImageFolder(args.data_path, transform=transforms.Compose([
        transforms.Lambda(lambda im: center_crop_arr(im, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ]))
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=int(tr.get("global_seed", 0)))
    num_workers = int(tr.get("num_workers", 8))
    steps_per_epoch = len(sampler) // bs
    total = int(tr["epochs"]) * steps_per_epoch if args.max_steps is None else args.max_steps

    # resume
    step, ck = 0, os.path.join(args.results_dir, "checkpoints", "last.pt")
    if os.path.exists(ck):
        s = torch.load(ck, map_location="cpu")
        vae.load_state_dict(s["decoder"], strict=False)
        disc.load_state_dict(s["disc"])
        opt_g.load_state_dict(s["opt_g"]); opt_d.load_state_dict(s["opt_d"])
        step = int(s["step"])
        log(f"resumed from {ck} at step {step}")

    def save(final=False):
        if rank != 0:
            return
        dec = {k: v.detach().cpu() for k, v in vae.decoder_state_dict().items()}
        state = {"step": step, "decoder": dec, "disc": disc.state_dict(),
                 "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict()}
        torch.save(state, ck + ".tmp"); os.replace(ck + ".tmp", ck)
        torch.save(dec, os.path.join(args.results_dir, "decoder.pt.tmp"))
        os.replace(os.path.join(args.results_dir, "decoder.pt.tmp"), os.path.join(args.results_dir, "decoder.pt"))
        if final:
            log(f"saved {os.path.join(args.results_dir, 'decoder.pt')}")

    # fixed images for reconstruction previews / PSNR
    plain = transforms.Compose([transforms.Lambda(lambda im: center_crop_arr(im, args.image_size)), transforms.ToTensor()])
    fixed = torch.stack([plain(ds.loader(ds.samples[i * 997 % len(ds)][0])) for i in range(16)]).to(device)

    @torch.no_grad()
    def preview():
        vae.decoder.eval(); vae.post_quant_conv.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            rec = vae.decode(vae.encode(fixed)).float().clamp(0, 1)
        vae.decoder.train(); vae.post_quant_conv.train()
        mse = ((rec - fixed) ** 2).mean(dim=(1, 2, 3))
        psnr = (10 * torch.log10(1 / mse.clamp_min(1e-10))).mean().item()
        lp = lpips(2 * fixed - 1, 2 * rec - 1).mean().item()
        if rank == 0:
            save_image(torch.cat([fixed[:8], rec[:8]]), os.path.join(args.results_dir, "recon", f"step_{step:07d}.png"), nrow=8)
        return psnr, lp

    ac = dict(device_type="cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16")
    l1_w, p_w = float(lc.get("l1_weight", 1.0)), float(lc.get("perceptual_weight", 1.0))
    disc_w, disc_start = float(lc.get("disc_weight", 0.5)), int(lc.get("disc_start", 0))
    log_every, ckpt_every = int(tr.get("log_interval", 100)), int(tr.get("checkpoint_steps", 5000))
    preview_every = int(tr.get("preview_steps", 2500))
    if step == 0:
        psnr, lp = preview()
        log(f"[step 0] before fine-tuning: PSNR {psnr:.2f} dB, LPIPS {lp:.4f} on 16 fixed train images")
    log(f"{len(ds)} images, global batch {gbs}, {steps_per_epoch} steps/epoch, {total} steps")

    t0, acc = time.time(), {}
    epoch = step // steps_per_epoch
    while step < total:
        sampler.set_epoch(epoch)
        skip = step - epoch * steps_per_epoch                # > 0 only when resuming mid-epoch
        loader = DataLoader(ds, batch_size=bs, sampler=SkipSampler(sampler, skip * bs), num_workers=num_workers,
                            pin_memory=True, drop_last=True)
        for x, _ in loader:
            if step >= total:
                break
            x = x.to(device, non_blocking=True)
            with torch.no_grad():
                z = vae.encode(x)                            # frozen encoder + projection (fp32)
            xr = 2 * x - 1
            # ---- generator (decoder) step
            with torch.autocast(**ac):
                xrec = 2 * G(z) - 1
                rec = (xr - xrec).abs().mean()
                perc = lpips(xr, xrec).mean()
                nll = l1_w * rec + p_w * perc
                use_gan = step >= disc_start and disc_w > 0
                if use_gan:
                    disc.requires_grad_(False)               # D only passes gradients to x_rec here
                    g_loss = -D.module(xrec).mean()
                    w = adaptive_weight(nll, g_loss, last_layer) * disc_w
                    loss = nll + w * g_loss
                else:
                    g_loss, w, loss = torch.zeros((), device=device), torch.zeros((), device=device), nll
            opt_g.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(g_params, float(tr.get("clip_grad", 1e9)))
            opt_g.step()
            # ---- discriminator step
            if use_gan:
                disc.requires_grad_(True)
                with torch.autocast(**ac):
                    logits_real = D(xr)
                    logits_fake = D(xrec.detach())
                    d_loss = hinge_d_loss(logits_real, logits_fake)
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                opt_d.step()
            else:
                d_loss = torch.zeros((), device=device)
            step += 1
            for k, v in (("loss", loss), ("l1", rec), ("lpips", perc), ("g", g_loss), ("d", d_loss), ("w", w), ("gnorm", gn)):
                acc[k] = acc.get(k, 0.0) + float(v)
            if step % log_every == 0:
                dt = time.time() - t0
                msg = ", ".join(f"{k} {v / log_every:.4f}" for k, v in acc.items())
                log(f"[ep {epoch} step {step}/{total}] {msg}, {log_every * gbs / dt:.0f} img/s, "
                    f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
                acc, t0 = {}, time.time()
            if step % preview_every == 0:
                psnr, lp = preview()
                log(f"[step {step}] PSNR {psnr:.2f} dB, LPIPS {lp:.4f}")
            if step % ckpt_every == 0:
                save()
        epoch += 1
    save(final=True)
    psnr, lp = preview()
    log(f"[final step {step}] PSNR {psnr:.2f} dB, LPIPS {lp:.4f}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
