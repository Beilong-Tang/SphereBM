"""CPU (mpmath) tables for exact spherical Brownian motion; no JAX import so that it can
be used from spawned worker processes. See exact_sphere.py."""
import multiprocessing as mproc

import numpy as np
import mpmath as mp


# ---------------------------------------------------------- law of M (CPU) --
def ancestral_pmf(t, theta, dps=80, tail=1e-12):
    """P(A_inf^theta(t) = m), m = 0,1,..., via Griffiths' series (high precision)."""
    with mp.workdps(dps):
        t_, th = mp.mpf(t), mp.mpf(theta)
        eps = mp.mpf(10) ** (-(dps // 2))
        pmf, total, m = [], mp.mpf(0), 0
        while total < 1 - tail:
            s, k, prev = mp.mpf(0), m, mp.inf
            while True:
                term = (
                    mp.exp(-k * (k + th - 1) * t_ / 2)
                    * (2 * k + th - 1)
                    * mp.rf(m + th, k - 1)
                    / (mp.factorial(m) * mp.factorial(k - m))
                )
                s += (-1) ** (k - m) * term
                if term < eps and term < prev:
                    break
                prev, k = term, k + 1
            pmf.append(max(float(s), 0.0))
            total += s
            m += 1
    p = np.array(pmf)
    return p / p.sum()


def normal_params(tau, theta):
    """Griffiths (1984) normal approximation of A_inf^theta(tau): (mu, sd), in mpmath."""
    with mp.workdps(50):
        tau = mp.mpf(tau)
        b = (theta - 1) * tau / 2
        if theta == 1:  # b = 0 limit
            return float(2 / tau), float(mp.sqrt(2 / (3 * tau)))
        eta = b / mp.expm1(b)
        mu = 2 * eta / tau
        var = mu * (eta + b) ** 2 * (1 + eta / (eta + b) - 2 * eta) / b**2
        return float(mu), float(mp.sqrt(var))


def _exact_entry(args):
    tau, theta, dps = args
    if (theta + 1) * np.exp(-theta * tau / 2) < 1e-15:  # past cutoff: M = 0
        return np.array([1.0])
    return ancestral_pmf(float(tau), int(theta), dps=dps)


def build_tables(d, tau_lo, tau_hi, n_tau=2048, mu_switch=200.0, dps=150, workers=30):
    theta = d - 1
    log_tau = np.linspace(np.log(tau_lo), np.log(tau_hi), n_tau)
    taus = np.exp(log_tau)
    mu, sd = np.array([normal_params(t, theta) for t in taus]).T
    exact = mu <= mu_switch
    # first index of the exact regime; grid points i >= i_star are exact
    i_star = int(np.argmax(exact)) if exact.any() else n_tau
    exact[i_star:] = True
    idx = np.nonzero(exact)[0]
    if len(idx):
        with mproc.get_context("spawn").Pool(min(workers, len(idx))) as pool:
            pmfs = pool.map(_exact_entry, [(float(taus[i]), theta, dps) for i in idx], chunksize=4)
        Kp = max(len(p) for p in pmfs)
    else:
        pmfs, Kp = [], 1
    pmf = np.zeros((n_tau, Kp))
    pmf[:, 0] = 1.0
    for i, p in zip(idx, pmfs):
        pmf[i] = 0.0
        pmf[i, : len(p)] = p
    # Calibrate the normal approximation's mean with the exact pmf at the switch point
    # (for theta = 2 the Griffiths mean is too large by a constant 1/6 for all tau checked).
    mu_shift = 0.0
    if 0 < i_star < n_tau:
        mu_shift = float(pmf[i_star] @ np.arange(Kp)) - normal_params(taus[i_star], theta)[0]
        mu[:i_star] += mu_shift
    return dict(log_tau=log_tau, mu=mu, sd=sd, i_star=np.array(i_star), pmf=pmf, mu_shift=np.array(mu_shift))


