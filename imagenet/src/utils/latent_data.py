"""Precomputed stage-1 latents (written by src/cache_latents.py) as a training dataset.

<root>/latents.npy  float16 [N, 2, C, H, W]: standardised, unprojected latents of each image and of its
                    horizontal flip (index 0 = original, 1 = flipped)
<root>/labels.npy   int64 [N]: ImageFolder class indices
<root>/meta.json    how the cache was made

__getitem__ picks the original or the flip at random (the RandomHorizontalFlip of the image pipeline), so the
stage-2 trainer sees the same augmentation as with on-the-fly encoding. The projection onto the sphere is done
by the trainer (stage-1 .prepare), so one cache serves the spherical and the vanilla (unprojected) runs.
"""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class LatentDataset(Dataset):
    def __init__(self, root: str, flip: bool = True):
        self.root, self.flip = str(root), flip
        with open(os.path.join(self.root, "meta.json")) as f:
            self.meta = json.load(f)
        if not self.meta.get("complete", False):
            raise RuntimeError(f"latent cache {self.root} is incomplete (meta.json has no complete=true)")
        self.labels = np.load(os.path.join(self.root, "labels.npy"))
        self._latents = None  # opened lazily, once per DataLoader worker

    def __len__(self):
        return len(self.labels)

    @property
    def latents(self):
        if self._latents is None:
            self._latents = np.load(os.path.join(self.root, "latents.npy"), mmap_mode="r")
        return self._latents

    def __getitem__(self, i):
        k = int(torch.randint(2, ())) if self.flip else 0
        z = torch.from_numpy(np.asarray(self.latents[i, k], dtype=np.float32))
        return z, int(self.labels[i])
