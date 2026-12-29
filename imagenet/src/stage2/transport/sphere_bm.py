"""
Score-based diffusion with exact spherical Brownian motion on a product of spheres
(ported from ddpm-torch-sphere/ddpm_torch/sphere.py, doc/sphere_diffusion.tex).

Latents are [B, C, H, W]; every token (one spatial position, C channels) is a point on
S^{C-1}, as in RJF's SphericalICPlan (F.normalize(x, dim=1)). Brownian motion on a product of
spheres is an independent Brownian motion on each factor, so the exact sampler and the exact
conditional score are applied token by token with d = C, all tokens of an image at the same time.

Time convention as in RJF: u = 0 data, u = 1 noise (uniform on every sphere).
Forward    standard spherical BM (generator 1/2 Laplacian) on the clock tau(u) = s(u) / (d-1),
           signal E<x_u, x_0> = exp(-s(u)/2) per token.
Exact law  x_u = (1-2Y) x0 + 2 sqrt(Y(1-Y)) xi,  Y | M ~ Beta(a, a+M),  M ~ A_inf^{d-1}(tau),
           a = (d-1)/2, xi uniform on the unit sphere of x0^perp.
Score      grad log p(x_u | x0) = E[M | z] / (1+z) (x0 - z x_u),  z = <x_u, x0>.

Schedules
  "slerp":  s(u) = -2 log cos(pi/2 kappa(u)),  kappa(u) = k u / (1 + (k-1) u) (RAE/RJF time shift k).
            Matches the signal of RJF's SLERP path, <x_t, x> = cos(t Omega) with Omega ~ pi/2, at the
            shifted time t = kappa(u) that RJF trains and samples on.
  "linear": s(u) = beta_min u + (beta_max - beta_min) u^2 / 2 (VP-SDE, as in ddpm-torch-sphere).

Training uses L levels at the cell centres u_l = (l + 1/2) / L. A level is drawn by sampling u
from RJF's time distribution (logit-normal) and taking its cell. Per-level tables (law of M,
posterior grid for E[M|z], output scale sigma_l) are computed once on CPU and cached.
"""
import math
import os
import numpy as np
import mpmath as mp
import torch
import torch.distributed as dist
from multiprocessing import Pool
from scipy.special import betaln, logsumexp


# --------------------------------------------------------------- schedules --
class SlerpMatchedSchedule:
    name = "slerp"

    def __init__(self, d, shift=1.0):
        self.d, self.shift = d, float(shift)

    def kappa(self, u):
        return self.shift * u / (1 + (self.shift - 1) * u)

    def s(self, u):
        with np.errstate(divide="ignore"):
            return -2 * np.log(np.cos(0.5 * np.pi * self.kappa(np.asarray(u, dtype=np.float64))))

    def tau(self, u):
        return self.s(u) / (self.d - 1)

    def tag(self):
        return f"slerp{self.shift:.4f}"


class LinearSchedule:
    name = "linear"

    def __init__(self, d, beta_min=0.1, beta_max=30.0, shift=1.0):
        self.d, self.beta_min, self.beta_max, self.shift = d, beta_min, beta_max, float(shift)

    def kappa(self, u):
        return self.shift * u / (1 + (self.shift - 1) * u)

    def s(self, u):
        u = self.kappa(np.asarray(u, dtype=np.float64))
        return self.beta_min * u + 0.5 * (self.beta_max - self.beta_min) * u ** 2

    def tau(self, u):
        return self.s(u) / (self.d - 1)

    def tag(self):
        return f"lin{self.beta_min}-{self.beta_max}_k{self.shift:.4f}"


# -------------------------------------------- law of M (from ddpm-torch-sphere) --
def ancestral_pmf(t, theta, dps=80, tail=1e-12):
    """P(A_inf^theta(t) = m), m = 0,1,..., via Griffiths' series (high precision)."""
    with mp.workdps(dps):
        t_, th = mp.mpf(t), mp.mpf(theta)
        eps = mp.mpf(10) ** (-(dps // 2))
        pmf, total, m = [], mp.mpf(0), 0
        while total < 1 - tail:
            s, k, prev = mp.mpf(0), m, mp.inf
            while True:
                term = (mp.exp(-k * (k + th - 1) * t_ / 2) * (2 * k + th - 1)
                        * mp.rf(m + th, k - 1) / (mp.factorial(m) * mp.factorial(k - m)))
                s += (-1) ** (k - m) * term
                if term < eps and term < prev:
                    break
                prev, k = term, k + 1
            pmf.append(max(float(s), 0.0))
            total += s
            m += 1
    p = np.array(pmf)
    return p / p.sum()


def M_law(tau, theta, mu_switch=50.0):
    """Regime of M at clock tau: ('zero',), ('normal', mu, sd) or ('exact', pmf)."""
    if (theta + 1) * np.exp(-theta * tau / 2) < 1e-15:
        return ("zero",)
    b = (theta - 1) * tau / 2
    eta = b / np.expm1(b) if b > 0 else 1.0
    mu = 2 * eta / tau
    if mu > mu_switch:
        var = (mu * (eta + b) ** 2 * (1 + eta / (eta + b) - 2 * eta) / b ** 2
               if b > 0 else 2 / (3 * tau))
        return ("normal", mu, np.sqrt(var))
    return ("exact", ancestral_pmf(float(tau), int(theta)))


def score_grid(law, d, max_pts=3000, width=12.0):
    """Strided support m and base_m = log q_m + log(stride) + log B(a,a) - log B(a,a+m),
    so that log p(x|x0) = logsumexp_m(base_m + m log w), w = (1+z)/2."""
    a = (d - 1) / 2
    if law[0] == "zero":
        m, lq = np.array([0]), np.array([0.0])
    elif law[0] == "normal":
        _, mu, sd = law
        m = np.arange(max(0, int(mu - width * sd)), int(mu + width * sd) + 2)
        lq = -0.5 * ((m - mu) / sd) ** 2
        lq = lq - logsumexp(lq)
    else:
        p = law[1]
        m = np.arange(len(p))
        with np.errstate(divide="ignore"):
            lq = np.log(p)
    stride = max(1, len(m) // max_pts)
    m, lq = m[::stride], lq[::stride]
    return m.astype(np.float64), lq + np.log(stride) + betaln(a, a) - betaln(a, a + m)


def _level_entry(args):
    tau, d = args
    law = M_law(tau, d - 1)
    return law, score_grid(law, d)


# ------------------------------------------------------------ level tables --
class SphereLevels:
    """Per-level tables (torch tensors) for the exact forward sampler and the exact
    conditional score on S^{d-1}. Level l in [0, L) is the time u_l = (l + 1/2) / L."""

    KEYS = ["u", "tau", "kind", "mu", "sd", "pmf", "grid_m", "grid_base", "sigma"]

    def __init__(self, d, sched, L=1000, cache_dir="cache", n_mc=10000, workers=16, device="cpu"):
        self.d, self.L, self.a, self.sched = d, L, (d - 1) / 2, sched
        u = (np.arange(L) + 0.5) / L
        path = os.path.join(cache_dir, f"spherebm_levels_d{d}_L{L}_{sched.tag()}.pt")
        if os.path.exists(path):
            tab = torch.load(path)
        else:
            tab = self._build(u, workers)
            self._set(tab, "cuda" if torch.cuda.is_available() else "cpu")
            tab["sigma"] = self._mc_sigma(n_mc).cpu()   # sigma_l^2 = 1 / E|score|^2 (Monte Carlo)
            os.makedirs(cache_dir, exist_ok=True)
            torch.save(tab, path + ".tmp")
            os.replace(path + ".tmp", path)
        self._set(tab, device)

    def _build(self, u, workers):
        taus = self.sched.tau(u)
        with Pool(workers) as pool:
            entries = pool.map(_level_entry, [(float(tau), self.d) for tau in taus], chunksize=1)
        L = self.L
        kind = torch.zeros(L, dtype=torch.long)        # 0 zero, 1 normal, 2 exact
        mu, sd = torch.zeros(L, dtype=torch.float64), torch.zeros(L, dtype=torch.float64)
        Kp = max([len(e[0][1]) for e in entries if e[0][0] == "exact"] + [1])
        pmf = torch.zeros(L, Kp, dtype=torch.float64)
        pmf[:, 0] = 1.0
        Kg = max(len(e[1][0]) for e in entries)
        grid_m = torch.zeros(L, Kg, dtype=torch.float64)
        grid_base = torch.full((L, Kg), -np.inf, dtype=torch.float64)
        for l, (law, (m, base)) in enumerate(entries):
            if law[0] == "normal":
                kind[l], mu[l], sd[l] = 1, law[1], law[2]
            elif law[0] == "exact":
                kind[l] = 2
                pmf[l] = 0.0
                pmf[l, :len(law[1])] = torch.from_numpy(law[1])
            grid_m[l, :len(m)] = torch.from_numpy(m)
            grid_base[l, :len(m)] = torch.from_numpy(base)
        return {"u": torch.from_numpy(u), "tau": torch.from_numpy(taus), "kind": kind, "mu": mu,
                "sd": sd, "pmf": pmf, "grid_m": grid_m, "grid_base": grid_base}

    def _set(self, tab, device):
        for k, v in tab.items():
            setattr(self, k, v.to(device))
        self.device = torch.device(device)

    def to(self, device):
        self._set({k: getattr(self, k) for k in self.KEYS}, device)
        return self

    # -------------------------------------------------------- GPU primitives --
    def sample_M(self, lvl):
        """M ~ A_inf^{d-1}(tau_l) for each level index in lvl (float64)."""
        normal = torch.normal(self.mu[lvl], self.sd[lvl]).round().clamp_min(0)
        exact = torch.multinomial(self.pmf[lvl], 1).squeeze(1).double()
        kind = self.kind[lvl]
        return torch.where(kind == 1, normal, torch.where(kind == 2, exact, torch.zeros_like(normal)))

    def sample_Y(self, lvl):
        """Y ~ Beta(a, a+M), z = 1 - 2Y is the cosine to the starting point (float64)."""
        M = self.sample_M(lvl)
        a = torch.full_like(M, self.a)
        return torch.distributions.Beta(a, a + M).sample()

    def score_coef(self, z, lvl, chunk=8192):
        """g(tau_l, z) = E[M | z] / (1+z), float64. Chunked: the grid has up to 3000 points."""
        z = z.double().clamp(-1 + 1e-12, 1.0)
        out = torch.empty_like(z)
        for i in range(0, z.numel(), chunk):
            zi, li = z[i:i + chunk], lvl[i:i + chunk]
            gm = self.grid_m[li]
            logits = self.grid_base[li] + gm * torch.log((1 + zi) / 2)[:, None]
            out[i:i + chunk] = (torch.softmax(logits, dim=1) * gm).sum(1) / (1 + zi)
        return out

    def q_sample(self, x0, lvl):
        """Exact forward sample x_u | x0 and the exact conditional score.
        x0: (N, d) unit rows, lvl: (N,) level indices. Returns x_u, score (N, d) in float64."""
        x0 = x0.double()
        Y = self.sample_Y(lvl)
        z = 1 - 2 * Y
        c = 2 * torch.sqrt(Y * (1 - Y))                     # = sqrt(1 - z^2), no cancellation
        g = torch.randn_like(x0)
        g = g - (g * x0).sum(1, keepdim=True) * x0
        xi = g / g.norm(dim=1, keepdim=True)
        xt = z[:, None] * x0 + c[:, None] * xi
        # x0 - z x_u = c (c x0 - z xi), computed without cancellation near z = 1
        score = (self.score_coef(z, lvl) * c)[:, None] * (c[:, None] * x0 - z[:, None] * xi)
        return xt, score

    @torch.no_grad()
    def _mc_sigma(self, n_mc):
        # |score| = g(tau, z) sqrt(1 - z^2) depends only on z
        sig = torch.empty(self.L, dtype=torch.float64, device=self.device)
        for l in range(self.L):
            lvl = torch.full((n_mc,), l, dtype=torch.long, device=self.device)
            Y = self.sample_Y(lvl)
            n2 = self.score_coef(1 - 2 * Y, lvl) ** 2 * 4 * Y * (1 - Y)
            sig[l] = 1 / n2.mean().sqrt()
        return sig


def build_levels(d, sched, L, cache_dir, device):
    """Rank 0 builds the cache, the other ranks wait at a barrier and load it."""
    distributed = dist.is_available() and dist.is_initialized()
    if distributed and dist.get_rank() != 0:
        dist.barrier()
    levels = SphereLevels(d, sched, L=L, cache_dir=cache_dir, device=device)
    if distributed and dist.get_rank() == 0:
        dist.barrier()
    return levels


# --------------------------------------------------------------- transport --
def _proj(v, x):
    """tangent projection at x along the channel (sphere) dimension of [B, C, H, W]"""
    return v - (v * x).sum(dim=1, keepdim=True) * x


def _expmap(x, v):
    nv = v.norm(dim=1, keepdim=True).clamp_min(1e-30)
    y = torch.cos(nv) * x + torch.sin(nv) * (v / nv)
    return y / y.norm(dim=1, keepdim=True)


class SphereBMTransport:
    """Drop-in for RJF's Transport (training_losses) with its own reverse-time sampler.

    The network sees sqrt(C) x_u (unit scale per channel, as RJF) and the time t = kappa(u_l) of its
    level (RJF's shifted time). Its output, projected token-wise to the tangent space, is trained to
    match sqrt(C) sigma_l grad log p(x_u | x0) (DSM, epsilon-like scaling: unit variance per entry
    at every level)."""

    def __init__(self, d, schedule="slerp", time_dist_shift=1.0, levels=1000,
                 time_dist_type="logit-normal_0_1", beta_min=0.1, beta_max=30.0,
                 cache_dir="cache", device="cpu"):
        self.d, self.L = d, levels
        if schedule == "slerp":
            self.sched = SlerpMatchedSchedule(d, time_dist_shift)
        elif schedule == "linear":
            self.sched = LinearSchedule(d, beta_min, beta_max, time_dist_shift)
        else:
            raise ValueError(f"unknown schedule {schedule!r}")
        self.levels = build_levels(d, self.sched, levels, cache_dir, device)
        u = (np.arange(levels) + 0.5) / levels
        self.t_model = torch.as_tensor(self.sched.kappa(u), dtype=torch.float32, device=device)
        self.time_dist = time_dist_type.split("_")
        if self.time_dist[0] not in ("uniform", "logit-normal"):
            raise NotImplementedError(f"Unknown time distribution type {time_dist_type}")

    def sample_levels(self, n, device):
        if self.time_dist[0] == "uniform":
            u = torch.rand(n, device=device)
        else:
            mu, sigma = float(self.time_dist[1]), float(self.time_dist[2])
            u = torch.sigmoid(mu + sigma * torch.randn(n, device=device))
        return (u * self.L).long().clamp_(0, self.L - 1)

    def _scale(self, lvl, x):
        return (math.sqrt(self.d) * self.levels.sigma[lvl]).to(x.dtype).view(-1, *[1] * (x.dim() - 1))

    def training_losses(self, model, x1, model_kwargs=None):
        """x1: [B, C, H, W] latents (data). Same interface as Transport.training_losses."""
        model_kwargs = model_kwargs or {}
        B, C, H, W = x1.shape
        assert C == self.d, f"latent channel dim {C} != sphere dimension {self.d}"
        x0 = torch.nn.functional.normalize(x1.float(), p=2, dim=1)
        lvl = self.sample_levels(B, x1.device)
        with torch.autocast("cuda", enabled=False):
            rows = x0.permute(0, 2, 3, 1).reshape(-1, C)
            xt, score = self.levels.q_sample(rows, lvl.repeat_interleave(H * W))
            xt = xt.float().view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
            target = score.float().view(B, H, W, C).permute(0, 3, 1, 2) * self._scale(lvl, x1.float())
        out = model(math.sqrt(self.d) * xt, self.t_model[lvl], **model_kwargs)
        pred = _proj(out.float(), xt)
        return {"loss": ((pred - target) ** 2).mean(dim=(1, 2, 3)), "pred": pred}

    def score(self, model_fn, x, k, **model_kwargs):
        lvl = torch.full((x.shape[0],), k, dtype=torch.long, device=x.device)
        out = model_fn(math.sqrt(self.d) * x, self.t_model[lvl], **model_kwargs).float()
        return _proj(out, x) / self._scale(lvl, x)

    def sampler(self, mode="ODE", num_steps=50):
        """Reverse process from the uniform law on every sphere at u = u_{L-1} down to u = 0.
        SDE: geodesic Euler-Maruyama of  dx = grad log p dtau + P_x o dW  (reverse clock tau).
        ODE: geodesic Euler of the probability-flow ODE  dx = 1/2 grad log p dtau.
        The score is evaluated at the level of the upper end of each step."""
        mode = mode.upper()
        if mode not in ("ODE", "SDE"):
            raise NotImplementedError(f"Invalid sampling mode {mode}.")
        ks = torch.linspace(self.L - 1, 0, num_steps).round().long().unique_consecutive().tolist()
        u = (np.arange(self.L) + 0.5) / self.L
        taus = [float(self.sched.tau(u[k])) for k in ks] + [0.0]

        @torch.no_grad()
        def _sample(init, model_fn, **model_kwargs):
            """returns [x_0] only (callers take [-1]): keeping all states would cost
            num_steps x the batch, ~100 GB for 1000 steps of 125 latents"""
            x = torch.nn.functional.normalize(init.float(), p=2, dim=1)
            for i, k in enumerate(ks):
                dtau = taus[i] - taus[i + 1]
                s = self.score(model_fn, x, k, **model_kwargs)
                if mode == "SDE":
                    v = dtau * s + math.sqrt(dtau) * _proj(torch.randn_like(x), x)
                else:
                    v = 0.5 * dtau * s
                x = _expmap(x, v)
            return [x]

        return _sample
