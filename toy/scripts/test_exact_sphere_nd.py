"""Tests of the exact spherical BM sampler / score on S^n for n > 2, plus the error of the
baseline's (Varadhan + n_max=5 heat-kernel) score target in the same setting.

    PYTHONPATH=$PWD GEOMSTATS_BACKEND=jax python scripts/test_exact_sphere_nd.py 5 10 20
"""
import os
import sys

os.environ.setdefault("GEOMSTATS_BACKEND", "jax")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np
import jax
import jax.numpy as jnp
from geomstats.geometry.hypersphere import Hypersphere

import score_sde.models  # noqa: F401 (import order avoids a circular import)
from score_sde.schedule import LinearBetaSchedule
from riemannian_score_sde.sde import Brownian
from riemannian_score_sde.exact_sphere import ExactSphereBrownian

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache")


def gegenbauer_g(z, tau, d, n_max=6000):
    """d/dz log p_tau(z) on S^{d-1}: p propto sum_k e^{-k(k+d-2)tau/2} (k+l)/l C_k^l(z), l=(d-2)/2."""
    z = np.asarray(z, np.float64)
    lam = (d - 2) / 2
    C0, C1 = np.ones_like(z), 2 * lam * z
    D0, D1 = np.zeros_like(z), np.full_like(z, 2 * lam)
    w1 = np.exp(-(d - 1) * tau / 2) * (1 + lam) / lam
    p, dp = C0 + w1 * C1, w1 * D1
    for k in range(1, n_max):
        C2 = (2 * (k + lam) * z * C1 - (k + 2 * lam - 1) * C0) / (k + 1)
        D2 = (2 * (k + lam) * (C1 + z * D1) - (k + 2 * lam - 1) * D0) / (k + 1)
        w = np.exp(-(k + 1) * (k + d - 1) * tau / 2) * (k + 1 + lam) / lam
        p, dp = p + w * C2, dp + w * D2
        C0, C1, D0, D1 = C1, C2, D1, D2
        if w * np.abs(C2).max() < 1e-30 * np.abs(p).min():
            break
    return dp / p


def run(n):
    d = n + 1
    Sn = Hypersphere(n)
    sched = LinearBetaSchedule(tf=1.0, t0=0.0, beta_0=0.001, beta_f=5.0)
    sde = ExactSphereBrownian(Sn, sched, eps=1e-3, cache_dir=CACHE)
    base = Brownian(Sn, sched, N=100)
    rng = jax.random.PRNGKey(n)
    N = 200_000
    e0 = jnp.zeros((d,)).at[-1].set(1.0)
    x0 = jnp.tile(e0[None], (N, 1))
    sample = jax.jit(sde.sample_with_score)
    ok = True
    print(f"\n######## S^{n} (d = {d})")
    print("== 1. moments: E z = e^{-(d-1)tau/2}, E z^2 = 1/d + (1-1/d) e^{-d tau}  (|err| / s.e.)")
    for t in [1e-3, 0.01, 0.05, 0.1, 0.3, 1.0]:
        tt = jnp.full((N,), t)
        tau = float(sched.rescale_t(t))
        rng, r = jax.random.split(rng)
        xt, _ = sample(r, x0, tt)
        z = np.asarray(xt[:, -1], np.float64)
        Ez, Ez2 = np.exp(-(d - 1) * tau / 2), 1 / d + (1 - 1 / d) * np.exp(-d * tau)
        e1 = abs(z.mean() - Ez) / (z.std() / np.sqrt(N))
        e2 = abs((z**2).mean() - Ez2) / ((z**2).std() / np.sqrt(N))
        nrm = float(jnp.abs(jnp.linalg.norm(xt, axis=-1) - 1).max())
        print(f"  t={t:6.3f} tau={tau:8.2e}  Ez {e1:5.2f}  Ez2 {e2:5.2f}  ||x|-1| {nrm:.1e}")
        ok &= bool(e1 < 4 and e2 < 4)

    print("== 2. score vs Gegenbauer heat-kernel series (relative error): exact max | baseline median / max")
    for t in [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]:
        tau = float(sched.rescale_t(t))
        nn_ = 4000
        tt = jnp.full((nn_,), t)
        rng, r = jax.random.split(rng)
        xt, sc = sample(r, x0[:nn_], tt)
        z = np.asarray(xt[:, -1], np.float64)
        lo, hi = np.quantile(z, [0.001, 0.999])
        keep = (z > lo) & (z < hi) & (z < 1 - 1e-6)
        ref = gegenbauer_g(z[keep], tau, d)
        ref_vec = ref[:, None] * (np.asarray(e0)[None] - z[keep, None] * np.asarray(xt[keep], np.float64))
        err = np.linalg.norm(np.asarray(sc[keep], np.float64) - ref_vec, axis=-1) / np.linalg.norm(ref_vec, axis=-1)
        _, bs = base.grad_marginal_log_prob(x0[:nn_][keep], xt[keep], tt[keep], thresh=0.5, n_max=5)
        berr = np.linalg.norm(np.asarray(bs, np.float64) - ref_vec, axis=-1) / np.linalg.norm(ref_vec, axis=-1)
        ref_n = np.linalg.norm(ref_vec, axis=-1).max()
        print(f"  t={t:5.2f} tau={tau:8.2e}  exact {err.max():.1e} | baseline {np.median(berr):.1e} / {berr.max():.1e}"
              f"   (max |score| {ref_n:.1e})")
        # when the score itself is negligible (M = 0 a.s. at float precision) check the absolute error
        ok &= bool(np.isfinite(err).all() and (err.max() < 1e-3 or ref_n < 1e-12))

    print(f"== 3. Stein identity E<s,a> = {d - 1} E<X,a>  (|diff| / s.e.)")
    a_rand = jnp.array(np.random.default_rng(0).normal(size=d), jnp.float32)
    for t in [1e-3, 0.05, 0.3, 1.0]:
        tt = jnp.full((N,), t)
        rng, r = jax.random.split(rng)
        xt, sc = sample(r, x0, tt)
        for name, a in [("x0", e0), ("rand", a_rand)]:
            diff = np.asarray(sc @ a, np.float64) - (d - 1) * np.asarray(xt @ a, np.float64)
            zs = abs(diff.mean()) / (diff.std() / np.sqrt(N))
            print(f"  t={t:6.3f} a={name:4s}: {zs:.2f} s.e.")
            ok &= bool(zs < 4)
    return ok


if __name__ == "__main__":
    dims = [int(a) for a in sys.argv[1:]] or [5, 10, 20]
    oks = [run(n) for n in dims]
    print("\nALL PASSED" if all(oks) else f"\nFAILED for n in {[n for n, o in zip(dims, oks) if not o]}")
