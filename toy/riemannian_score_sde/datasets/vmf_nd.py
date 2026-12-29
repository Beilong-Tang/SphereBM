"""Mixture of von Mises-Fisher distributions on S^n for any n, with exact log-density.

Sampling uses Wood's (1994) rejection algorithm in numpy (geomstats' vMF sampler cannot be
vmapped for n > 2). The component means are drawn from `mean_seed`, independently of the
training seed, so every seed learns the same target distribution.
"""
import numpy as np
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from scipy.special import ive


def _log_vmf_const(p, kappa):
    """log C_p(kappa) w.r.t. the surface measure of S^{p-1} in R^p."""
    nu = p / 2 - 1
    return nu * np.log(kappa) - (p / 2) * np.log(2 * np.pi) - (np.log(ive(nu, kappa)) + kappa)


def sample_vmf(rs, mu, kappa, n):
    """n samples from vMF(mu, kappa) on S^{p-1} (Wood 1994)."""
    p = mu.shape[0]
    b = (p - 1) / (2 * kappa + np.sqrt(4 * kappa**2 + (p - 1) ** 2))
    x0 = (1 - b) / (1 + b)
    c = kappa * x0 + (p - 1) * np.log(1 - x0**2)
    w = np.empty(0)
    while w.size < n:
        m = 2 * (n - w.size) + 16
        z = rs.beta((p - 1) / 2, (p - 1) / 2, size=m)
        ww = (1 - (1 + b) * z) / (1 - (1 - b) * z)
        u = rs.uniform(size=m)
        ok = kappa * ww + (p - 1) * np.log(1 - x0 * ww) - c >= np.log(u)
        w = np.concatenate([w, ww[ok]])
    w = w[:n]
    v = rs.normal(size=(n, p))
    v -= (v @ mu)[:, None] * mu[None]
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return w[:, None] * mu[None] + np.sqrt(np.clip(1 - w**2, 0, None))[:, None] * v


class vMFMixtureND:
    def __init__(self, batch_dims, rng, manifold, K=8, kappa_per_dim=10.0, mean_seed=1234, **kwargs):
        self.manifold = manifold
        self.p = manifold.dim + 1
        self.batch_dims = batch_dims
        mrs = np.random.RandomState(mean_seed)
        mu = mrs.normal(size=(K, self.p))
        self.mu = mu / np.linalg.norm(mu, axis=-1, keepdims=True)
        self.kappa = float(kappa_per_dim * manifold.dim)
        self.weights = np.full(K, 1.0 / K)
        self.log_c = float(_log_vmf_const(self.p, self.kappa))
        seed = int(np.asarray(rng).ravel()[-1]) % (2**31)
        self.rs = np.random.RandomState(seed)

    def __iter__(self):
        return self

    def __next__(self):
        n = int(np.prod(self.batch_dims))
        k = self.rs.choice(len(self.weights), size=n, p=self.weights)
        x = np.empty((n, self.p))
        for j in range(len(self.weights)):
            idx = np.nonzero(k == j)[0]
            if len(idx):
                x[idx] = sample_vmf(self.rs, self.mu[j], self.kappa, len(idx))
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        return jnp.asarray(x, jnp.float32), None

    def log_prob(self, x):
        lp = self.log_c + self.kappa * (x @ jnp.asarray(self.mu, x.dtype).T) + jnp.log(self.weights)
        return logsumexp(lp, axis=-1)
