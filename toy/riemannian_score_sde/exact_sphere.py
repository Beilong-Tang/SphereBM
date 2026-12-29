"""
Exact spherical Brownian motion for Riemannian score-based models on S^{d-1}
(polar_diffusion_experiment/doc/sphere_diffusion.tex), JAX version for this repo.

Convention (matches the repo's Brownian SDE and geomstats heat kernel):
    forward SDE  dX = sqrt(beta(t)) P_X o dW,  generator beta(t)/2 Laplacian,
    unit-sphere clock  tau(t) = int_0^t beta = beta_schedule.rescale_t(t).
Here d = manifold.dim + 1 is the ambient dimension, a = (d-1)/2, theta = d-1.

Exact sample   X_t = (1-2Y) x0 + 2 sqrt(Y(1-Y)) xi,  Y | M ~ Beta(a, a+M),
               M ~ A_inf^{theta}(tau) (Kingman coalescent lineage count),
               xi uniform on the unit sphere of the tangent space at x0.
Exact score    grad log p(x_t | x0) = E[M | z] / (1+z) * (x0 - z x_t),  z = <x_t, x0>,
               pi(m | z) propto q_m(tau) w^m / B(a, a+m),  w = (1+z)/2.

Unlike the MNIST implementation (fixed time levels), t is continuous here (as in the
repo's DSM loss). Everything that depends on tau is tabulated on a log-spaced tau grid:
  * normal regime  (E M > mu_switch, small tau): mu(tau), sd(tau) of Griffiths' normal
    approximation (computed in mpmath), interpolated in log tau;
  * exact regime   (larger tau): exact pmf of M (Griffiths' series, mpmath), interpolated
    geometrically (log pmf linear in log tau, exact for the single-exponential tail).
    Sampling M and the score use the same interpolated law.
Precision: all quantities are computed from Y (not from z = <x_t, x0>, which loses
precision in float32 near z = 1): log w = log1p(-Y), 1+z = 2(1-Y), and
x0 - z x_t = c (c x0 - z xi) with c = 2 sqrt(Y(1-Y)).
"""
import os
import hashlib
import logging
import numpy as np
from scipy.special import gammaln as np_gammaln

import jax
import jax.numpy as jnp

from riemannian_score_sde.sde import Brownian
from riemannian_score_sde.exact_sphere_tables import build_tables

log = logging.getLogger(__name__)


def gamma_mt(rng, k, rounds=8):
    """Gamma(k) samples for k >= 1 (array), Marsaglia & Tsang (2000), vectorised over the
    batch with a fixed number of unrolled proposal rounds (no while_loop: on GPU every
    while_loop iteration syncs with the host, which is very slow when the GPU is shared).
    The acceptance probability is >= 0.95 per round, so an entry is left unaccepted with
    probability <= 0.05^8 < 4e-11; such entries get the last proposal. The acceptance test
    is written in terms of L = log v to stay accurate in float32 for very large k."""
    dd = k - 1.0 / 3.0
    c = 1.0 / jnp.sqrt(9.0 * dd)
    r1, r2 = jax.random.split(rng)
    x = jax.random.normal(r1, (rounds, *k.shape))
    u = 1.0 - jax.random.uniform(r2, (rounds, *k.shape))  # in (0, 1]
    t = c * x
    ok = t > -1.0
    L = 3.0 * jnp.log1p(jnp.where(ok, t, 0.0))  # log v, v = (1 + c x)^3
    f = jnp.where(jnp.abs(L) < 1e-2, L**2 / 2 + L**3 / 6 + L**4 / 24, jnp.expm1(L) - L)
    accept = ok & (jnp.log(u) < 0.5 * x**2 - dd * f)
    accept = accept.at[-1].set(True)
    first = jnp.argmax(accept, axis=0)  # first accepted round
    L_acc = jnp.take_along_axis(L, first[None], axis=0)[0]
    return dd * jnp.exp(L_acc)


# ------------------------------------------------------------ JAX SDE class --
class ExactSphereBrownian(Brownian):
    """Brownian motion on S^{d-1} with exact marginal sampling and exact conditional score."""

    def __init__(
        self,
        manifold,
        beta_schedule,
        N=100,
        eps=1e-3,
        n_tau=2048,
        mu_switch=200.0,
        dps=150,
        K=1024,
        width=12.0,
        cache_dir=None,
        fast_beta=True,
    ):
        super().__init__(manifold, beta_schedule, N=N)
        self.fast_beta = fast_beta
        self.d = manifold.dim + 1
        self.a = (self.d - 1) / 2
        self.K, self.width = K, width
        tau_lo = 0.5 * float(beta_schedule.rescale_t(beta_schedule.t0 + eps))
        tau_hi = 1.01 * float(beta_schedule.rescale_t(beta_schedule.tf))
        key = f"d{self.d}_lo{tau_lo:.6e}_hi{tau_hi:.6e}_n{n_tau}_mu{mu_switch}_dps{dps}_v2"
        cache_dir = cache_dir or os.path.join(os.getcwd(), "cache")
        path = os.path.join(cache_dir, f"exact_sphere_{hashlib.md5(key.encode()).hexdigest()[:10]}.npz")
        if os.path.exists(path):
            tab = dict(np.load(path))
        else:
            log.info(f"Building exact sphere BM tables ({key})")
            tab = build_tables(self.d, tau_lo, tau_hi, n_tau, mu_switch, dps)
            os.makedirs(cache_dir, exist_ok=True)
            tmp = path + f".{os.getpid()}.tmp.npz"
            np.savez(tmp, **tab)
            os.replace(tmp, path)
        self.n_tau = n_tau
        self.log_tau = jnp.asarray(tab["log_tau"], jnp.float32)
        self.log_mu = jnp.asarray(np.log(tab["mu"]), jnp.float32)
        self.log_sd = jnp.asarray(np.log(tab["sd"]), jnp.float32)
        self.i_star = int(tab["i_star"])
        pmf = tab["pmf"]
        self.Kp = pmf.shape[1]
        # pmfs are interpolated geometrically in log tau (exact for the e^{-k(k+theta-1)tau/2} terms)
        self.log_pmf = jnp.asarray(np.log(np.maximum(pmf, 1e-300)).clip(-600.0), jnp.float32)
        m = np.arange(self.Kp)
        a = self.a
        # -log B(a, a+m) + log B(a, a), exact in float64
        self.exact_m = jnp.asarray(m, jnp.float32)
        self.exact_base = jnp.asarray(
            np_gammaln(2 * a + m) - np_gammaln(a + m) - np_gammaln(2 * a) + np_gammaln(a),
            jnp.float32,
        )
        log.info(
            f"Exact sphere BM: d={self.d}, tau in [{tau_lo:.2e}, {tau_hi:.2e}], "
            f"normal regime below tau={np.exp(tab['log_tau'][min(self.i_star, n_tau - 1)]):.3e}, Kp={self.Kp}, "
            f"normal mean shift={float(tab['mu_shift']):+.4f}"
        )

    # ------------------------------------------------------------ helpers --
    def _interp(self, tau):
        """Index i and weight lam such that log tau = (1-lam) lt[i] + lam lt[i+1]."""
        lt = jnp.clip(jnp.log(tau), self.log_tau[0], self.log_tau[-1])
        i = jnp.clip(jnp.searchsorted(self.log_tau, lt) - 1, 0, self.n_tau - 2)
        lam = (lt - self.log_tau[i]) / (self.log_tau[i + 1] - self.log_tau[i])
        return i, jnp.clip(lam, 0.0, 1.0)

    def _laws(self, tau):
        i, lam = self._interp(tau)
        mu = jnp.exp((1 - lam) * self.log_mu[i] + lam * self.log_mu[i + 1])
        sd = jnp.exp((1 - lam) * self.log_sd[i] + lam * self.log_sd[i + 1])
        is_normal = i < self.i_star
        log_pmf = (1 - lam)[:, None] * self.log_pmf[i] + lam[:, None] * self.log_pmf[i + 1]
        return is_normal, mu, sd, log_pmf  # unnormalised log pmf

    def sample_M(self, rng, tau):
        is_normal, mu, sd, log_pmf = self._laws(tau)
        r1, r2 = jax.random.split(rng)
        M_norm = jnp.maximum(jnp.round(mu + sd * jax.random.normal(r1, mu.shape)), 0.0)
        M_ex = jax.random.categorical(r2, log_pmf, axis=-1).astype(jnp.float32)
        return jnp.where(is_normal, M_norm, M_ex)

    def sample_Y(self, rng, M):
        """Y ~ Beta(a, a+M). Returns (Y, log(1-Y)), both computed without forming 1 - Y
        by subtraction (Y can be ~1e-6 or ~1 - 1e-7 in float32)."""
        if self.a == 1.0:  # d = 3: Beta(1, 1+M) closed form, 1 - Y = u^{1/(1+M)}
            u = 1.0 - jax.random.uniform(rng, M.shape)  # in (0, 1], never 0
            log1mY = jnp.log(u) / (1.0 + M)
            return -jnp.expm1(log1mY), log1mY
        r1, r2 = jax.random.split(rng)
        if self.fast_beta:
            # Gamma(a) with 2a = d-1 integer: half a chi-square with d-1 degrees of freedom
            g1 = 0.5 * jnp.sum(jax.random.normal(r1, (*M.shape, self.d - 1)) ** 2, axis=-1)
            g2 = gamma_mt(r2, self.a + M)  # shape >= a >= 1
        else:
            g1 = jax.random.gamma(r1, jnp.full_like(M, self.a))
            g2 = jax.random.gamma(r2, self.a + M)
        g1, g2 = jnp.maximum(g1, 1e-30), jnp.maximum(g2, 1e-30)
        return g1 / (g1 + g2), jnp.log(g2) - jnp.log(g1 + g2)

    def expected_M(self, tau, logw):
        """E[M | z] given log w = log((1+z)/2) = log(1-Y), via the posterior
        pi(m|z) propto q_m w^m / B(a,a+m). logw must be finite."""
        is_normal, mu, sd, log_pmf = self._laws(tau)
        # normal regime: strided grid around mu, centred at mu for float32 precision
        a = self.a
        m_lo = jnp.maximum(0.0, jnp.floor(mu - self.width * sd))
        stride = jnp.maximum(1.0, jnp.ceil(2 * self.width * sd / self.K))
        dm = m_lo[:, None] + stride[:, None] * jnp.arange(self.K)[None, :] - mu[:, None]
        # log Gamma(x+a) - log Gamma(x+2a) = -a log(x + (3a-1)/2) + O(x^-2)  (exact for a=1)
        dlogB = -a * jnp.log1p(dm / (mu[:, None] + (3 * a - 1) / 2))
        Ln = -0.5 * (dm / sd[:, None]) ** 2 - dlogB + dm * logw[:, None]
        EM_norm = mu + jnp.sum(jax.nn.softmax(Ln, axis=-1) * dm, axis=-1)
        # exact regime
        Le = log_pmf + self.exact_base[None, :] + self.exact_m[None, :] * logw[:, None]
        EM_ex = jnp.sum(jax.nn.softmax(Le, axis=-1) * self.exact_m[None, :], axis=-1)
        return jnp.where(is_normal, EM_norm, EM_ex)

    def _tangent_unit(self, rng, x0):
        g = jax.random.normal(rng, x0.shape)
        g = g - jnp.sum(g * x0, -1, keepdims=True) * x0
        return g / jnp.linalg.norm(g, axis=-1, keepdims=True)

    # ------------------------------------------------------------ interface --
    def sample_with_score(self, rng, x0, t):
        """Exact x_t ~ p_t(. | x0) and exact grad log p_t(x_t | x0). x0: (B, d), t: (B,)."""
        tau = self.beta_schedule.rescale_t(t)
        r1, r2, r3 = jax.random.split(rng, 3)
        M = self.sample_M(r1, tau)
        Y, log1mY = self.sample_Y(r2, M)
        xi = self._tangent_unit(r3, x0)
        z = 1 - 2 * Y
        one_m_Y = jnp.exp(log1mY)  # > 0
        c = 2 * jnp.sqrt(Y * one_m_Y)
        xt = z[:, None] * x0 + c[:, None] * xi
        xt = xt / jnp.linalg.norm(xt, axis=-1, keepdims=True)
        g = self.expected_M(tau, log1mY) / (2 * one_m_Y)
        score = (g * c)[:, None] * (c[:, None] * x0 - z[:, None] * xi)
        return xt, score

    def sq_score_table(self, eps=1e-3, n_t=512, n_mc=4096, seed=0):
        """Monte-Carlo table of E||grad log p_t(x_t | x0)||^2 on a uniform t-grid over
        [t0 + eps, tf]. By isotropy it depends on t only (x0 = e_1). Call outside jit."""
        ts = np.linspace(float(self.t0) + eps, float(self.tf), n_t)
        x0 = jnp.zeros((n_mc, self.d)).at[:, 0].set(1.0)
        f = jax.jit(lambda r, t: jnp.mean(jnp.sum(self.sample_with_score(r, x0, jnp.full((n_mc,), t))[1] ** 2, -1)))
        rngs = jax.random.split(jax.random.PRNGKey(seed), n_t)
        e = np.array([float(f(r, t)) for r, t in zip(rngs, ts)], np.float64)
        return jnp.asarray(ts, jnp.float32), jnp.asarray(np.log(np.maximum(e, 1e-300)).clip(-600.0), jnp.float32)

    def marginal_sample(self, rng, x, t, return_hist=False):
        if return_hist:
            return super().marginal_sample(rng, x, t, return_hist=True)
        return self.sample_with_score(rng, x, t)[0]

    def grad_marginal_log_prob(self, x0, x, t, **kwargs):
        """Exact score at an arbitrary x (z computed from x; less precise near z=1)."""
        tau = self.beta_schedule.rescale_t(t)
        z = jnp.clip(jnp.sum(x * x0, -1), -1 + 1e-6, 1.0)
        g = self.expected_M(tau, jnp.log((1 + z) / 2)) / (1 + z)
        return None, g[:, None] * (x0 - z[:, None] * x)
