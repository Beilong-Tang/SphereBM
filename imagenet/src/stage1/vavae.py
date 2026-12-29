"""Stage 1 for VAE latents on a product of spheres (Meral et al. 2026, arXiv 2605.15193, Sec. 3.3).

VA-VAE (f16, d = 32): a 256x256 image -> 16 x 16 tokens of 32 channels. Pipeline, per token:
    z = mode of the posterior            (deterministic; the encoder is frozen)
    z = (z - mean_c) / std_c             (LightningDiT's per-channel standardisation, latents_stats.pt)
    z = sqrt(d) z / |z|                  (projection onto S^{d-1}(sqrt d); project=False keeps the raw latent)
decode() undoes the standardisation and runs the decoder. With project=True it first re-projects every token
to radius sqrt(d), so samples on the unit sphere, or at any radius (the sampling script multiplies by
--default-radius), decode the same way.

Same interface as stage1.RAE: encode(x) and decode(z) work on images in [0, 1] and latents [B, C, H, W];
latent_dim, encoder_patch_size and base_patches describe the latent grid.
The decoder is the one fine-tuned on projected latents by src/train_stage1_vae.py (pretrained_decoder_path);
without it, the original VA-VAE decoder is used.
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ldm_autoencoder import Decoder, DiagonalGaussianDistribution, Encoder


def load_vavae_state(path: str) -> dict:
    """The VA-VAE Lightning checkpoint's state_dict (also holds loss.discriminator.* and loss.perceptual_loss.*)."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    return sd.get("state_dict", sd)


class SphericalVAE(nn.Module):
    def __init__(
        self,
        ckpt_path: str,
        stats_path: Optional[str] = None,
        embed_dim: int = 32,
        ch_mult=(1, 1, 2, 2, 4),
        downsample: int = 16,
        project: bool = True,
        pretrained_decoder_path: Optional[str] = None,
        image_size: int = 256,
    ):
        super().__init__()
        self.encoder = Encoder(ch_mult=tuple(ch_mult), z_channels=embed_dim)
        self.decoder = Decoder(ch_mult=tuple(ch_mult), z_channels=embed_dim, attn_resolutions=(16,))
        self.quant_conv = nn.Conv2d(2 * embed_dim, 2 * embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(embed_dim, embed_dim, 1)
        sd = load_vavae_state(ckpt_path)
        own = {k: v for k, v in sd.items() if k.split(".")[0] in ("encoder", "decoder", "quant_conv", "post_quant_conv")}
        self.load_state_dict(own, strict=True)
        print(f"[SphericalVAE] loaded VA-VAE from {ckpt_path}")
        if pretrained_decoder_path is not None:
            self.load_decoder(pretrained_decoder_path)

        if stats_path is not None:
            stats = torch.load(stats_path, map_location="cpu")
            mean, std = stats["mean"].float().view(1, -1, 1, 1), stats["std"].float().view(1, -1, 1, 1)
        else:
            mean, std = torch.zeros(1, embed_dim, 1, 1), torch.ones(1, embed_dim, 1, 1)
        self.register_buffer("latent_mean", mean, persistent=False)
        self.register_buffer("latent_std", std, persistent=False)

        self.embed_dim = self.latent_dim = self.hidden_size = embed_dim
        self.project = bool(project)
        self.radius = math.sqrt(embed_dim)
        self.encoder_patch_size = downsample
        self.encoder_input_size = image_size
        self.base_patches = (image_size // downsample) ** 2

        self.encoder.requires_grad_(False)
        self.quant_conv.requires_grad_(False)

    # ---------------------------------------------------------------- decoder weights --
    def decoder_state_dict(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if k.startswith(("decoder.", "post_quant_conv."))}

    def load_decoder(self, path: str) -> None:
        sd = torch.load(path, map_location="cpu")
        sd = sd.get("ema", sd)
        missing = set(self.decoder_state_dict()) - set(sd)
        extra = set(sd) - set(self.decoder_state_dict())
        if missing or extra:
            raise KeyError(f"decoder checkpoint {path}: missing {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]}")
        self.load_state_dict(sd, strict=False)
        print(f"[SphericalVAE] loaded fine-tuned decoder from {path}")

    # ---------------------------------------------------------------- latent maps --
    def to_sphere(self, z: torch.Tensor) -> torch.Tensor:
        """Token-wise projection onto S^{d-1}(sqrt d) along the channel dimension."""
        return self.radius * F.normalize(z.float(), p=2, dim=1)

    def standardize(self, z: torch.Tensor) -> torch.Tensor:
        return (z.float() - self.latent_mean) / self.latent_std

    def prepare(self, z_std: torch.Tensor) -> torch.Tensor:
        """Standardised latent (e.g. from a latent cache) -> what encode() returns."""
        return self.to_sphere(z_std) if self.project else z_std.float()

    # ---------------------------------------------------------------- encode / decode --
    @torch.no_grad()
    def encode_standardized(self, x: torch.Tensor) -> torch.Tensor:
        """Images in [0, 1] -> standardised posterior mode, not projected (this is what the latent cache stores)."""
        h = self.encoder(2 * x - 1)
        moments = self.quant_conv(h)
        z = DiagonalGaussianDistribution(moments).mode()
        return self.standardize(z)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.prepare(self.encode_standardized(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latents [B, d, h, w] -> images in [0, 1] (not clamped, like RAE.decode)."""
        z = self.to_sphere(z) if self.project else z.float()
        z = z * self.latent_std + self.latent_mean
        x = self.decoder(self.post_quant_conv(z))
        return (x + 1) / 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))
